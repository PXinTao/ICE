"""Bounded appearance perturbations used during Stage-1 pretraining and Stage-2 calibration.

Geometry and pixel-aligned segmentation labels remain unchanged.
"""
from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

ULTRASOUND_SCALES = (0.30, 0.25, 0.25, 0.08, 0.20)  # log_gamma, log_contrast, depth_gain, speckle, axial_blur


def ultrasound_perturbation(
    image: Tensor,
    strength: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply synthetic ultrasound acquisition shift to a Bx1xHxW image in [0, 1].

    Returns:
        perturbed: Bx1xHxW tensor in [0, 1]
        params:    Bx5 relative perturbation parameters (first 3 signed, last 2 nonnegative)
    """
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError(f"Expected Bx1xHxW grayscale tensor, got {tuple(image.shape)}")
    bsz = image.shape[0]
    dev = generator.device if generator is not None else image.device
    params = torch.rand((bsz, 5), device=dev, dtype=torch.float32, generator=generator).to(image.device)
    params[:, :3] = params[:, :3] * 2.0 - 1.0
    params = params * float(strength)

    p = params.view(bsz, 5, 1, 1)
    x = image.float().clamp(0.0, 1.0)
    x = x.clamp_min(1e-6).pow(torch.exp(p[:, 0:1] * ULTRASOUND_SCALES[0]))
    mean = x.mean(dim=(-2, -1), keepdim=True)
    x = mean + (x - mean) * torch.exp(p[:, 1:2] * ULTRASOUND_SCALES[1])
    depth = torch.linspace(-1.0, 1.0, image.shape[-2], device=image.device).view(1, 1, -1, 1)
    x = x * torch.exp(depth * p[:, 2:3] * ULTRASOUND_SCALES[2])
    noise = torch.randn(tuple(image.shape), device=dev, dtype=torch.float32, generator=generator).to(image.device)
    x = x * (1.0 + p[:, 3:4] * ULTRASOUND_SCALES[3] * noise)
    kernel = torch.tensor([0.25, 0.5, 0.25], device=image.device).view(1, 1, 3, 1)
    smoothed = F.conv2d(F.pad(x, (0, 0, 1, 1), mode="reflect"), kernel)
    blend = p[:, 4:5] * ULTRASOUND_SCALES[4]
    x = x * (1.0 - blend) + smoothed * blend
    # Preserve exact zero letterbox background
    x = torch.where(image > 0, x, torch.zeros_like(x))
    return x.clamp(0.0, 1.0).to(image.dtype), params


def rgb_perturbation(
    image: Tensor,
    strength: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply synthetic RGB photometric shift to a Bx3xHxW image in [0, 1].

    Returns:
        perturbed: Bx3xHxW tensor in [0, 1]
        params:    Bx9 relative perturbation parameters
    """
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError(f"Expected Bx3xHxW RGB tensor, got {tuple(image.shape)}")
    bsz = image.shape[0]
    dev = generator.device if generator is not None else image.device
    params = (torch.rand((bsz, 9), device=dev, dtype=torch.float32, generator=generator) * 2.0 - 1.0).to(
        image.device
    ) * float(strength)

    def _p(idx: int) -> Tensor:
        return params[:, idx : idx + 1, None, None]

    x = image.float().clamp(0.0, 1.0)
    x = x * (1.0 + 0.25 * _p(0))
    mean = x.mean(dim=(-2, -1), keepdim=True)
    x = mean + (x - mean) * (1.0 + 0.35 * _p(1))
    x = x.clamp(1e-5, 1.0).pow(torch.exp(0.35 * _p(2)))
    gray = (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    x = gray + (x - gray) * (1.0 + 0.40 * _p(3))
    x = x * torch.exp(0.20 * params[:, 4:7, None, None])
    params[:, 7:9] = params[:, 7:9].abs()
    noise = torch.randn(tuple(image.shape), device=dev, dtype=torch.float32, generator=generator).to(image.device)
    x = x + 0.025 * _p(7) * noise
    blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
    x = x * (1.0 - 0.70 * _p(8)) + blurred * (0.70 * _p(8))
    return x.clamp(0.0, 1.0).to(image.dtype), params


def apply_appearance_perturbation(
    image: Tensor,
    modality: str,
    strength: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    if modality == "ultrasound":
        return ultrasound_perturbation(image, strength=strength, generator=generator)
    if modality == "rgb":
        return rgb_perturbation(image, strength=strength, generator=generator)
    raise ValueError(f"Unknown modality: {modality!r}")
