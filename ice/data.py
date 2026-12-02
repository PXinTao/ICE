"""Clean folder-based datasets and aspect-preserving letterbox pad/unpad utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset
import torch.nn.functional as F

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(directory: Path) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise RuntimeError(f"No images found in {directory}")
    return files


def find_mask(mask_dir: Path | None, stem: str) -> Path | None:
    if mask_dir is None or not Path(mask_dir).is_dir():
        return None
    mask_dir = Path(mask_dir)
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        cand = mask_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def letterbox_resize(
    tensor: Tensor,
    target_size: int,
    mode: str = "bilinear",
) -> tuple[Tensor, Tensor, tuple[int, int, int, int]]:
    """Resize CxHxW tensor preserving aspect ratio and zero-pad to target_size x target_size.

    Returns:
        padded:       CxSxS tensor
        valid_region: 1xSxS binary mask marking the unpadded valid image region (Omega)
        box:          (top, left, new_h, new_w) for exact unpadding back to native resolution
    """
    _, h, w = tensor.shape
    scale = float(target_size) / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    kw = {"align_corners": False} if mode == "bilinear" else {}
    resized = F.interpolate(tensor.unsqueeze(0), size=(new_h, new_w), mode=mode, **kw).squeeze(0)

    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    padded = tensor.new_zeros((tensor.shape[0], target_size, target_size))
    padded[:, top : top + new_h, left : left + new_w] = resized

    valid = tensor.new_zeros((1, target_size, target_size))
    valid[:, top : top + new_h, left : left + new_w] = 1.0
    return padded, valid, (top, left, new_h, new_w)


def unpad_to_native(
    tensor: Tensor,
    box: tuple[int, int, int, int],
    orig_size: tuple[int, int],
    mode: str = "bilinear",
) -> Tensor:
    """Crop the unpadded valid region Omega and resize back to (orig_h, orig_w)."""
    top, left, new_h, new_w = box
    cropped = tensor[..., top : top + new_h, left : left + new_w]
    if cropped.ndim == 3:
        cropped = cropped.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    kw = {"align_corners": False} if mode == "bilinear" else {}
    restored = F.interpolate(cropped, size=orig_size, mode=mode, **kw)
    return restored.squeeze(0) if squeeze else restored


def load_image_tensor(path: Path, modality: str) -> tuple[Tensor, tuple[int, int]]:
    img = Image.open(path)
    if modality == "ultrasound":
        arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0)
    elif modality == "rgb":
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    else:
        raise ValueError(f"Unsupported modality: {modality!r}")
    return tensor, (int(tensor.shape[-2]), int(tensor.shape[-1]))


def load_mask_tensor(path: Path) -> Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    mask = (arr > 127.5).astype(np.float32) if arr.max() > 1.0 else (arr > 0.5).astype(np.float32)
    return torch.from_numpy(mask).unsqueeze(0)


def save_image_tensor(tensor: Tensor, path: Path, modality: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = tensor.detach().cpu().float().clamp(0.0, 1.0)
    arr = (x * 255.0).round().to(torch.uint8).numpy()
    if modality == "ultrasound":
        Image.fromarray(arr[0], mode="L").save(path)
    else:
        Image.fromarray(np.transpose(arr, (1, 2, 0)), mode="RGB").save(path)


class FolderSegmentationDataset(Dataset):
    """Generic image/mask folder dataset.

    Expected layout:
        root/
          images/   (*.png / *.jpg / ...)
          masks/    (optional; matched by file stem)
    """

    def __init__(
        self,
        root: str | Path,
        modality: str = "ultrasound",
        image_size: int = 256,
        letterbox: bool = True,
        domain_id: int = 0,
        require_masks: bool = False,
        augment_flip: bool = False,
    ):
        self.root = Path(root)
        self.image_dir = self.root / "images" if (self.root / "images").is_dir() else self.root
        self.mask_dir = self.root / "masks" if (self.root / "masks").is_dir() else None
        self.modality = modality
        self.image_size = int(image_size)
        self.letterbox = bool(letterbox)
        self.domain_id = int(domain_id)
        self.augment_flip = bool(augment_flip)

        self.samples: list[tuple[Path, Path | None]] = []
        for img_path in list_images(self.image_dir):
            mask_path = find_mask(self.mask_dir, img_path.stem)
            if require_masks and mask_path is None:
                continue
            self.samples.append((img_path, mask_path))
        if not self.samples:
            raise RuntimeError(f"No valid samples found in {self.root} (require_masks={require_masks}).")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path, mask_path = self.samples[idx]
        image, orig_size = load_image_tensor(img_path, self.modality)
        has_mask = mask_path is not None
        mask = load_mask_tensor(mask_path) if has_mask else torch.zeros((1, *orig_size), dtype=torch.float32)

        if self.augment_flip and torch.rand(()).item() < 0.5:
            image = image.flip(-1)
            mask = mask.flip(-1)

        if self.letterbox:
            image, valid_region, box = letterbox_resize(image, self.image_size, mode="bilinear")
            mask, _, _ = letterbox_resize(mask, self.image_size, mode="nearest")
        else:
            image = F.interpolate(
                image.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            ).squeeze(0)
            mask = F.interpolate(
                mask.unsqueeze(0), size=(self.image_size, self.image_size), mode="nearest"
            ).squeeze(0)
            valid_region = torch.ones((1, self.image_size, self.image_size), dtype=torch.float32)
            box = (0, 0, self.image_size, self.image_size)

        return {
            "image": image,
            "mask": (mask > 0.5).float(),
            "mask_valid": torch.tensor(has_mask, dtype=torch.bool),
            "valid_region": valid_region,
            "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
            "path": str(img_path),
            "stem": img_path.stem,
            "orig_size": torch.tensor(orig_size, dtype=torch.long),
            "box": torch.tensor(box, dtype=torch.long),
        }


class DualSourceDataset(Dataset):
    """Samples batches from a primary source domain (domain_id=0) and optional auxiliary source (domain_id=1)."""

    def __init__(
        self,
        primary: FolderSegmentationDataset,
        auxiliary: FolderSegmentationDataset | None = None,
        primary_ratio: float = 0.67,
        virtual_length: int = 100000,
    ):
        self.primary = primary
        self.auxiliary = auxiliary
        self.primary_ratio = float(primary_ratio) if auxiliary is not None else 1.0
        self.virtual_length = int(virtual_length)

    def __len__(self) -> int:
        return self.virtual_length

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.auxiliary is None or torch.rand(()).item() < self.primary_ratio:
            j = int(torch.randint(len(self.primary), ()).item())
            return self.primary[j]
        j = int(torch.randint(len(self.auxiliary), ()).item())
        return self.auxiliary[j]
