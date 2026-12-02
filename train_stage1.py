#!/usr/bin/env python3
"""Stage-1 Training: Reference Pretraining (G_0) and primary-source reference code extraction."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ice.data import DualSourceDataset, FolderSegmentationDataset
from ice.losses import stage1_objective
from ice.models import ReferenceNetwork
from ice.utils import (
    ModelEMA,
    load_yaml,
    resolve_amp_dtype,
    save_stage1_checkpoint,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ICE Stage-1: Reference Pretraining")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config (e.g. configs/ultrasound.yaml)")
    parser.add_argument("--primary-dir", type=str, required=True, help="Primary source folder (with images/ and masks/)")
    parser.add_argument("--aux-dir", type=str, default=None, help="Optional auxiliary source folder (images/ and optional masks/)")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save Stage-1 checkpoints")
    parser.add_argument("--steps", type=int, default=None, help="Override Stage-1 optimization steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override microbatch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def extract_primary_reference(
    model: ReferenceNetwork,
    primary_ds: FolderSegmentationDataset,
    device: torch.device,
    strategy: str = "nearest_to_mean",
    batch_size: int = 16,
    num_workers: int = 0,
) -> torch.Tensor:
    """Compute primary-source reference appearance code r from primary training images only."""
    model.eval()
    loader = DataLoader(primary_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    codes = []
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        codes.append(model.appearance_encoder(img).float().cpu())
    all_codes = torch.cat(codes, dim=0)
    mean_code = all_codes.mean(dim=0)
    if strategy == "mean":
        return mean_code
    if strategy == "nearest_to_mean":
        dists = (all_codes - mean_code.unsqueeze(0)).pow(2).sum(dim=1)
        return all_codes[int(dists.argmin())]
    raise ValueError(f"Unknown reference_strategy: {strategy!r}; expected 'nearest_to_mean' or 'mean'.")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 2026)))

    device = torch.device(args.device)
    data_cfg = cfg["data"]
    s1 = cfg["stage1"]

    steps = int(args.steps or s1["steps"])
    batch_size = int(args.batch_size or s1["batch_size"])
    grad_accum = int(args.grad_accum or s1["grad_accum"])
    num_workers = int(data_cfg.get("num_workers", 4)) if device.type == "cuda" else 0

    primary_ds = FolderSegmentationDataset(
        root=args.primary_dir,
        modality=data_cfg["modality"],
        image_size=data_cfg["image_size"],
        letterbox=data_cfg.get("letterbox", True),
        domain_id=0,
        require_masks=False,
        augment_flip=True,
    )
    aux_ds = (
        FolderSegmentationDataset(
            root=args.aux_dir,
            modality=data_cfg["modality"],
            image_size=data_cfg["image_size"],
            letterbox=data_cfg.get("letterbox", True),
            domain_id=1,
            require_masks=False,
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

    num_domains = 2 if aux_ds is not None else 1
    model = ReferenceNetwork(
        model_cfg=cfg["model"],
        modality=data_cfg["modality"],
        num_domains=num_domains,
    ).to(device)
    ema = ModelEMA(model, decay=float(s1.get("ema_decay", 0.999)))

    base_lr = float(s1["lr"])
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        weight_decay=float(s1.get("weight_decay", 0.01)),
    )
    amp_dtype = resolve_amp_dtype(s1.get("amp", "bf16"), device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    warmup_steps = int(s1.get("warmup_steps", 500))
    grad_clip = float(s1.get("grad_clip", 1.0))
    save_every = int(s1.get("save_every", 500))
    log_every = int(s1.get("log_every", 20))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_iter = iter(loader)
    pbar = tqdm(range(1, steps + 1), desc="Stage-1 Pretraining")
    model.train()

    for step in pbar:
        lr = base_lr * min(1.0, step / max(1, warmup_steps))
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        last_metrics: dict[str, float] = {}

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            batch = {
                k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                loss, last_metrics = stage1_objective(model, batch, cfg, step=step)
                scaled_loss = loss / grad_accum
            scaler.scale(scaled_loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)

        if step % log_every == 0 or step == 1 or step == steps:
            pbar.set_postfix(
                loss=f"{last_metrics['total']:.4f}",
                rec=f"{last_metrics['reconstruction']:.4f}",
                seg=f"{last_metrics['aux_seg']:.4f}",
                ramp=f"{last_metrics['ramp']:.2f}",
            )
        if save_every > 0 and step % save_every == 0 and step < steps:
            save_stage1_checkpoint(out_dir / f"stage1_step{step:06d}.pt", ema.ema, step, cfg)

    # Extract fixed primary-source reference appearance code r (without augmentation)
    primary_eval_ds = FolderSegmentationDataset(
        root=args.primary_dir,
        modality=data_cfg["modality"],
        image_size=data_cfg["image_size"],
        letterbox=data_cfg.get("letterbox", True),
        domain_id=0,
        require_masks=False,
        augment_flip=False,
    )
    ref_code = extract_primary_reference(
        ema.ema,
        primary_eval_ds,
        device=device,
        strategy=str(s1.get("reference_strategy", "nearest_to_mean")),
        num_workers=num_workers,
    )
    ema.ema.set_reference(ref_code)

    final_path = out_dir / "stage1_final.pt"
    save_stage1_checkpoint(final_path, ema.ema, steps, cfg)
    print(f"Saved Stage-1 EMA checkpoint with primary reference code r -> {final_path}")


if __name__ == "__main__":
    main()
