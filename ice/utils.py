"""Shared utilities: seeding, config loading, EMA, checkpoints, and evaluation metrics."""
from __future__ import annotations

from copy import deepcopy
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import yaml

from .models import ICECorrector, ReferenceNetwork


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_amp_dtype(amp: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    amp = str(amp or "none").lower()
    if amp == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if amp == "fp16":
        return torch.float16
    return None


class ModelEMA:
    """Exponential moving average of model weights and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = deepcopy(model).eval()
        self.ema.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for p_ema, p in zip(self.ema.parameters(), model.parameters()):
            if p.requires_grad:
                p_ema.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for b_ema, b in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b)


def save_stage1_checkpoint(path: str | Path, model: ReferenceNetwork, step: int, cfg: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "stage1",
            "step": int(step),
            "model_config": model.config_dict(),
            "train_config": deepcopy(cfg),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_stage1_checkpoint(path: str | Path, device: torch.device) -> ReferenceNetwork:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = deepcopy(ckpt["model_config"])
    inner_cfg = deepcopy(mcfg["model"])
    inner_cfg["load_pretrained_architecture"] = bool(
        inner_cfg.get("pretrained", False) or inner_cfg.get("pretrained_path")
    )
    inner_cfg["pretrained"] = False
    inner_cfg["pretrained_path"] = None
    model = ReferenceNetwork(
        model_cfg=inner_cfg,
        modality=mcfg["modality"],
        num_domains=mcfg["num_domains"],
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device)


def save_stage2_checkpoint(path: str | Path, corrector: ICECorrector, step: int, cfg: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "stage2",
            "step": int(step),
            "model_config": corrector.config_dict(),
            "train_config": deepcopy(cfg),
            "state_dict": corrector.state_dict(),
        },
        path,
    )


def load_stage2_checkpoint(path: str | Path, device: torch.device) -> tuple[ICECorrector, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = deepcopy(ckpt["model_config"])
    inner_cfg = deepcopy(mcfg["model"])
    inner_cfg["load_pretrained_architecture"] = bool(
        inner_cfg.get("pretrained", False) or inner_cfg.get("pretrained_path")
    )
    inner_cfg["pretrained"] = False
    inner_cfg["pretrained_path"] = None
    base = ReferenceNetwork(
        model_cfg=inner_cfg,
        modality=mcfg["modality"],
        num_domains=mcfg["num_domains"],
    )
    corrector = ICECorrector(base, gate_init=float(mcfg.get("gate_init", 0.10)))
    corrector.load_state_dict(ckpt["state_dict"], strict=True)
    return corrector.to(device).eval(), ckpt.get("train_config", {})


@torch.no_grad()
def binary_dice_iou(probs: Tensor, target: Tensor, threshold: float = 0.5) -> tuple[float, float]:
    pred = (probs.float() >= threshold).float()
    tgt = (target.float() >= 0.5).float()
    inter = float((pred * tgt).sum())
    denom = float(pred.sum() + tgt.sum())
    union = float(pred.sum() + tgt.sum() - inter)
    dice = (2.0 * inter / denom) if denom > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return dice, iou


@torch.no_grad()
def sod_maxf_mae(probs: Tensor, target: Tensor, num_thresholds: int = 255) -> tuple[float, float]:
    p = probs.float().clamp(0.0, 1.0).reshape(-1)
    y = (target.float() >= 0.5).float().reshape(-1)
    mae = float((p - y).abs().mean())
    beta2 = 0.3
    thresholds = torch.linspace(0.0, 1.0, num_thresholds, device=p.device)
    best_f = 0.0
    y_sum = float(y.sum())
    for thr in thresholds:
        pred = (p >= thr).float()
        tp = float((pred * y).sum())
        if tp == 0.0:
            continue
        prec = tp / float(pred.sum())
        rec = tp / max(y_sum, 1e-8)
        f = (1.0 + beta2) * prec * rec / (beta2 * prec + rec + 1e-8)
        if f > best_f:
            best_f = f
    return best_f, mae
