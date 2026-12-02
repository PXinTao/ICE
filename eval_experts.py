#!/usr/bin/env python3
"""Evaluation CLI: Compare Raw vs. +ICE on any user-supplied frozen segmentation expert(s)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from ice.data import (
    find_mask,
    letterbox_resize,
    list_images,
    load_image_tensor,
    load_mask_tensor,
    unpad_to_native,
)
from ice.experts import load_experts
from ice.losses import round8_ste
from ice.utils import binary_dice_iou, load_stage2_checkpoint, sod_maxf_mae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Raw vs. +ICE across frozen segmentation experts")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained ICE checkpoint (ice_final.pt)")
    parser.add_argument("--data-dir", type=str, required=True, help="Test dataset folder containing images/ and masks/")
    parser.add_argument(
        "--experts",
        nargs="+",
        required=True,
        help="One or more frozen expert specs: 'module:factory_fn', 'torchscript:/path.ts', or 'demo:ultrasound'",
    )
    parser.add_argument("--image-size", type=int, default=None, help="ICE working size (defaults to checkpoint config)")
    parser.add_argument("--no-letterbox", action="store_true", help="Disable aspect-preserving letterbox")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    corrector, train_cfg = load_stage2_checkpoint(args.checkpoint, device=device)
    data_cfg = train_cfg.get("data", {})

    image_size = int(args.image_size or data_cfg.get("image_size", 256 if corrector.modality == "ultrasound" else 320))
    letterbox = (not args.no_letterbox) and bool(data_cfg.get("letterbox", corrector.modality == "ultrasound"))
    experts = load_experts(args.experts, device=device)

    root = Path(args.data_dir)
    img_dir = root / "images" if (root / "images").is_dir() else root
    mask_dir = root / "masks"
    files = list_images(img_dir)

    stats = {
        e.name: {"raw_dice": [], "ice_dice": [], "raw_iou": [], "ice_iou": [], "raw_f": [], "ice_f": []}
        for e in experts
    }
    alphas: list[float] = []

    for img_path in tqdm(files, desc="Evaluating Raw vs. +ICE"):
        mask_path = find_mask(mask_dir, img_path.stem)
        if mask_path is None:
            continue
        raw, orig_size = load_image_tensor(img_path, corrector.modality)
        mask = load_mask_tensor(mask_path).unsqueeze(0).to(device)

        if letterbox:
            x, _, box = letterbox_resize(raw, image_size, mode="bilinear")
        else:
            x = F.interpolate(raw.unsqueeze(0), size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
            box = (0, 0, image_size, image_size)

        out = corrector(x.unsqueeze(0).to(device), return_details=True)
        alphas.append(float(out["alpha"].item()))
        corr_work = out["image"].squeeze(0)

        if letterbox:
            corr_native = unpad_to_native(corr_work, box, orig_size, mode="bilinear")
        else:
            corr_native = F.interpolate(corr_work.unsqueeze(0), size=orig_size, mode="bilinear", align_corners=False).squeeze(0)

        raw_in = round8_ste(raw.unsqueeze(0).to(device))
        ice_in = round8_ste(corr_native.unsqueeze(0).to(device))

        for expert in experts:
            raw_prob = expert(raw_in).sigmoid()
            ice_prob = expert(ice_in).sigmoid()
            r_dice, r_iou = binary_dice_iou(raw_prob, mask)
            i_dice, i_iou = binary_dice_iou(ice_prob, mask)
            stats[expert.name]["raw_dice"].append(r_dice * 100.0)
            stats[expert.name]["ice_dice"].append(i_dice * 100.0)
            stats[expert.name]["raw_iou"].append(r_iou * 100.0)
            stats[expert.name]["ice_iou"].append(i_iou * 100.0)
            if corrector.modality == "rgb":
                r_f, _ = sod_maxf_mae(raw_prob, mask)
                i_f, _ = sod_maxf_mae(ice_prob, mask)
                stats[expert.name]["raw_f"].append(r_f * 100.0)
                stats[expert.name]["ice_f"].append(i_f * 100.0)

    n = len(alphas)
    if n == 0:
        raise RuntimeError(f"No matched image/mask pairs found in {root}")

    print(f"\nEvaluated {n} images | Mean gate alpha(x) = {sum(alphas)/n:.4f}")
    print("-" * 76)
    if corrector.modality == "rgb":
        print(f"{'Expert':24s} | {'Raw maxF':>9s} | {'+ICE maxF':>9s} | {'Gain':>8s} | {'+ICE Dice':>9s}")
        print("-" * 76)
        for name, s in stats.items():
            rf = sum(s["raw_f"]) / n
            inf = sum(s["ice_f"]) / n
            idice = sum(s["ice_dice"]) / n
            print(f"{name:24s} | {rf:8.2f}% | {inf:8.2f}% | {inf - rf:+7.2f} | {idice:8.2f}%")
    else:
        print(f"{'Expert':24s} | {'Raw Dice':>9s} | {'+ICE Dice':>9s} | {'Gain':>8s} | {'+ICE IoU':>9s}")
        print("-" * 76)
        for name, s in stats.items():
            rd = sum(s["raw_dice"]) / n
            id_ = sum(s["ice_dice"]) / n
            iiou = sum(s["ice_iou"]) / n
            print(f"{name:24s} | {rd:8.2f}% | {id_:8.2f}% | {id_ - rd:+7.2f} | {iiou:8.2f}%")
    print("-" * 76)


if __name__ == "__main__":
    main()
