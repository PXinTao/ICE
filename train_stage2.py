#!/usr/bin/env python3
"""Stage-2 Training: Multi-Expert Calibration with exact MGDA and input-adaptive gating."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ice.data import DualSourceDataset, FolderSegmentationDataset
from ice.experts import load_experts
from ice.losses import stage2_expert_objective
from ice.mgda import MGDAGradientAccumulator
from ice.models import ICECorrector
from ice.perturbations import apply_appearance_perturbation
from ice.utils import (
    ModelEMA,
    load_stage1_checkpoint,
    load_yaml,
    resolve_amp_dtype,
    save_stage2_checkpoint,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ICE Stage-2: Multi-Expert Calibration (MGDA)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--stage1-ckpt", type=str, required=True, help="Path to Stage-1 checkpoint (stage1_final.pt)")
    parser.add_argument("--primary-dir", type=str, required=True, help="Primary source folder (images/ + masks/)")
    parser.add_argument("--aux-dir", type=str, default=None, help="Optional labeled auxiliary source folder (images/ + masks/)")
    parser.add_argument(
        "--experts",
        nargs="+",
        required=True,
        help="One or more frozen expert specs: 'module:factory_fn', 'torchscript:/path.ts', or 'demo:ultrasound'",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save Stage-2 ICE checkpoints")
    parser.add_argument("--steps", type=int, default=None, help="Override Stage-2 optimization steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override microbatch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 2026)))

    device = torch.device(args.device)
    data_cfg = cfg["data"]
    s2 = cfg["stage2"]

    steps = int(args.steps or s2["steps"])
    batch_size = int(args.batch_size or s2["batch_size"])
    grad_accum = int(args.grad_accum or s2["grad_accum"])
    num_workers = int(data_cfg.get("num_workers", 4)) if device.type == "cuda" else 0

    primary_ds = FolderSegmentationDataset(
        root=args.primary_dir,
        modality=data_cfg["modality"],
        image_size=data_cfg["image_size"],
        letterbox=data_cfg.get("letterbox", True),
        domain_id=0,
        require_masks=True,
        augment_flip=True,
    )
    aux_ds = (
        FolderSegmentationDataset(
            root=args.aux_dir,
            modality=data_cfg["modality"],
            image_size=data_cfg["image_size"],
            letterbox=data_cfg.get("letterbox", True),
            domain_id=1,
            require_masks=True,
            augment_flip=True,
        )
        if args.aux_dir
        else None
    )
    train_ds = DualSourceDataset(
        primary=primary_ds,
        auxiliary=aux_ds,
        primary_ratio=float(data_cfg.get("primary_ratio", 0.67)),
        virtual_length=max(steps * batch_size * grad_accum + 16, 1024),
    )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # Load frozen Stage-1 base (with reference code r) and wrap in ICECorrector
    base = load_stage1_checkpoint(args.stage1_ckpt, device=device)
    corrector = ICECorrector(base, gate_init=float(s2.get("gate_init", 0.10))).to(device)
    ema = ModelEMA(corrector, decay=float(s2.get("ema_decay", 0.999)))

    # Load user-supplied frozen representative experts
    experts = load_experts(args.experts, device=device)
    print(f"Loaded {len(experts)} frozen calibration expert(s): {[e.name for e in experts]}")

    trainable_params = corrector.trainable_parameters()
    base_lr = float(s2["lr"])
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=base_lr,
        weight_decay=float(s2.get("weight_decay", 0.01)),
    )
    mgda_acc = MGDAGradientAccumulator(trainable_params, num_experts=len(experts), grad_accum=grad_accum)
    amp_dtype = resolve_amp_dtype(s2.get("amp", "bf16"), device)

    warmup_steps = int(s2.get("warmup_steps", 300))
    grad_clip = float(s2.get("grad_clip", 1.0))
    clean_prob = float(s2.get("clean_probability", 0.25))
    pert_strength = float(s2.get("perturbation_strength", 1.0))
    save_every = int(s2.get("save_every", 500))
    log_every = int(s2.get("log_every", 20))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_iter = iter(loader)
    pbar = tqdm(range(1, steps + 1), desc="Stage-2 MGDA Calibration")
    corrector.train()

    for step in pbar:
        lr = base_lr * min(1.0, step / max(1, warmup_steps))
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        mgda_acc.clear()
        mean_alpha = 0.0
        mean_task = 0.0

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            region = batch["valid_region"].to(device, non_blocking=True)

            # Mix clean source images and appearance-perturbed views so alpha(x) learns
            # mild edits on in-distribution inputs and stronger correction under shift.
            if torch.rand(()).item() >= clean_prob:
                input_img, _ = apply_appearance_perturbation(
                    image, corrector.modality, strength=pert_strength
                )
            else:
                input_img = image

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = corrector(input_img, return_details=True)
                corrected = out["image"]
                mean_alpha += float(out["alpha"].detach().mean()) / grad_accum

            for e_idx, expert in enumerate(experts):
                loss, info = stage2_expert_objective(
                    expert=expert,
                    corrected=corrected,
                    raw_image=input_img,
                    mask=mask,
                    region=region,
                    s2_cfg=s2,
                )
                mgda_acc.add(e_idx, loss, retain_graph=(e_idx < len(experts) - 1))
                mean_task += info["task"] / (grad_accum * len(experts))

        mgda_info = mgda_acc.assign()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite MGDA gradient norm at step {step}.")
        optimizer.step()
        ema.update(corrector)

        if step % log_every == 0 or step == 1 or step == steps:
            pbar.set_postfix(
                task=f"{mean_task:.4f}",
                alpha=f"{mean_alpha:.3f}",
                w=mgda_info["weights"],
            )
        if save_every > 0 and step % save_every == 0 and step < steps:
            save_stage2_checkpoint(out_dir / f"ice_step{step:06d}.pt", ema.ema, step, cfg)

    final_path = out_dir / "ice_final.pt"
    save_stage2_checkpoint(final_path, ema.ema, steps, cfg)
    print(f"Saved calibrated ICE EMA checkpoint -> {final_path}")


if __name__ == "__main__":
    main()
