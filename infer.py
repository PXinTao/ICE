#!/usr/bin/env python3
"""Inference CLI: Correct a single image or a folder of images with a trained ICE checkpoint."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from ice.data import (
    letterbox_resize,
    list_images,
    load_image_tensor,
    save_image_tensor,
    unpad_to_native,
)
from ice.utils import load_stage2_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ICE Inference: Correct unseen-domain images in pixel space")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained ICE checkpoint (ice_final.pt)")
    parser.add_argument("--input", type=str, required=True, help="Input image file or directory of images")
    parser.add_argument("--output", type=str, required=True, help="Output image file or directory")
    parser.add_argument("--image-size", type=int, default=None, help="Working resolution (defaults to checkpoint config)")
    parser.add_argument("--no-letterbox", action="store_true", help="Use direct resize instead of aspect-preserving letterbox")
    parser.add_argument("--save-alpha-csv", type=str, default=None, help="Optional CSV path to log per-image gate alpha(x)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def correct_single_image(
    corrector,
    image_path: Path,
    image_size: int,
    letterbox: bool,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    raw, orig_size = load_image_tensor(image_path, corrector.modality)
    if letterbox:
        x, _, box = letterbox_resize(raw, image_size, mode="bilinear")
    else:
        x = F.interpolate(raw.unsqueeze(0), size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
        box = (0, 0, image_size, image_size)

    out = corrector(x.unsqueeze(0).to(device), return_details=True)
    corrected = out["image"].squeeze(0).cpu()
    alpha = float(out["alpha"].item())

    if letterbox:
        restored = unpad_to_native(corrected, box, orig_size, mode="bilinear")
    else:
        restored = F.interpolate(corrected.unsqueeze(0), size=orig_size, mode="bilinear", align_corners=False).squeeze(0)
    return restored.clamp(0.0, 1.0), alpha


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    corrector, train_cfg = load_stage2_checkpoint(args.checkpoint, device=device)
    data_cfg = train_cfg.get("data", {})

    image_size = int(args.image_size or data_cfg.get("image_size", 256 if corrector.modality == "ultrasound" else 320))
    letterbox = (not args.no_letterbox) and bool(data_cfg.get("letterbox", corrector.modality == "ultrasound"))

    in_path = Path(args.input)
    out_path = Path(args.output)
    records: list[tuple[str, float]] = []

    if in_path.is_file():
        restored, alpha = correct_single_image(corrector, in_path, image_size, letterbox, device)
        save_image_tensor(restored, out_path, corrector.modality)
        records.append((in_path.name, alpha))
        print(f"Corrected {in_path.name} (alpha={alpha:.4f}) -> {out_path}")
    elif in_path.is_dir():
        out_path.mkdir(parents=True, exist_ok=True)
        files = list_images(in_path)
        for img_file in tqdm(files, desc="ICE Inference"):
            restored, alpha = correct_single_image(corrector, img_file, image_size, letterbox, device)
            save_image_tensor(restored, out_path / f"{img_file.stem}.png", corrector.modality)
            records.append((img_file.name, alpha))
        mean_alpha = sum(a for _, a in records) / len(records)
        print(f"Corrected {len(records)} images (mean alpha={mean_alpha:.4f}) -> {out_path}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {in_path}")

    if args.save_alpha_csv:
        csv_path = Path(args.save_alpha_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["filename", "alpha"])
            for name, alpha in records:
                writer.writerow([name, f"{alpha:.6f}"])
        print(f"Saved per-image alpha values -> {csv_path}")


if __name__ == "__main__":
    main()
