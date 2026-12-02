"""Core building blocks for structure-preserving, appearance-modulated image correction."""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def group_norm(channels: int, max_groups: int = 16) -> nn.GroupNorm:
    groups = min(max_groups, max(1, channels // 2))
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            group_norm(out_channels),
            nn.SiLU(inplace=False),
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            ConvNormAct(in_channels, out_channels, stride=stride),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            group_norm(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.body(x) + self.skip(x))


def spatial_normalize(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Per-sample, per-channel spatial normalization computed in FP32 for AMP stability."""
    val = x.float()
    var, mean = torch.var_mean(val, dim=(-2, -1), correction=0, keepdim=True)
    return ((val - mean) * torch.rsqrt(var + eps)).to(x.dtype)


class StructureBottleneck(nn.Module):
    """Normalized, simplex-bounded spatial structure maps (prevents appearance leakage)."""

    def __init__(self, in_channels: int, out_maps: int, temperature: float = 1.0):
        super().__init__()
        if out_maps < 2 or temperature <= 0:
            raise ValueError("out_maps >= 2 and positive temperature are required.")
        self.project = nn.Conv2d(in_channels, out_maps, kernel_size=1)
        self.temperature = float(temperature)

    def forward(self, x: Tensor) -> Tensor:
        normed = spatial_normalize(x) if x.shape[-2] * x.shape[-1] > 1 else x
        logits = self.project(normed)
        return torch.softmax(logits.float() / self.temperature, dim=1).to(x.dtype)


class SpatialGateModulation(nn.Module):
    """Spatially gated scale-and-shift modulation conditioned on the global appearance code.

    Zero-initialized appearance affine starts at identity; spatial gates depend solely
    on the structure branch so appearance vectors cannot inject foreign spatial geometry.
    """

    def __init__(self, channels: int, structure_channels: int, appearance_dim: int):
        super().__init__()
        self.channels = channels
        self.appearance_affine = nn.Linear(appearance_dim, 2 * channels)
        nn.init.zeros_(self.appearance_affine.weight)
        nn.init.zeros_(self.appearance_affine.bias)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(structure_channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, 2 * channels, kernel_size=1),
        )

    def forward(self, x: Tensor, structure: Tensor, appearance: Tensor) -> Tensor:
        struct = F.interpolate(structure, size=x.shape[-2:], mode="bilinear", align_corners=False)
        gate_gamma, gate_beta = self.spatial_gate(struct).chunk(2, dim=1)
        gamma, beta = self.appearance_affine(appearance).view(-1, 2 * self.channels, 1, 1).chunk(2, dim=1)
        gamma = gamma * (1.0 + 0.5 * torch.tanh(gate_gamma))
        beta = beta * (1.0 + 0.5 * torch.tanh(gate_beta))
        return spatial_normalize(x) * (1.0 + torch.tanh(gamma)) + torch.tanh(beta)


class ModulatedResidualBlock(nn.Module):
    def __init__(self, channels: int, structure_channels: int, appearance_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.mod1 = SpatialGateModulation(channels, structure_channels, appearance_dim)
        self.mod2 = SpatialGateModulation(channels, structure_channels, appearance_dim)

    def forward(self, x: Tensor, structure: Tensor, appearance: Tensor) -> Tensor:
        h = F.silu(self.mod1(self.conv1(x), structure, appearance))
        h = self.mod2(self.conv2(h), structure, appearance)
        return F.silu((x + h) * 0.7071067811865475)
