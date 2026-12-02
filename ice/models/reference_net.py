"""Stage-1 Reference Pretraining network (G_0): E_s, E_a, modulated decoder D, and auxiliary heads."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .blocks import (
    ConvNormAct,
    ModulatedResidualBlock,
    ResidualBlock,
    StructureBottleneck,
    group_norm,
)


class StructureEncoder(nn.Module):
    """Multi-scale structure encoder E_s outputting a 5-level bounded spatial pyramid."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        arch = str(cfg.get("architecture", "resnet34"))
        self.architecture = arch
        self.gradient_checkpointing = bool(cfg.get("gradient_checkpointing", False))
        self.imagenet_normalization = bool(cfg.get("imagenet_normalization", True))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        pretrained = bool(cfg.get("pretrained", False))
        pretrained_path = cfg.get("pretrained_path")
        restore_bn = bool(cfg.get("load_pretrained_architecture", False))
        self.freeze_bn = bool(cfg.get("freeze_backbone_bn", True)) and (
            pretrained or bool(pretrained_path) or restore_bn
        )

        if arch in ("resnet18", "resnet34", "resnet50"):
            from torchvision import models

            registry = {
                "resnet18": (models.resnet18, models.ResNet18_Weights),
                "resnet34": (models.resnet34, models.ResNet34_Weights),
                "resnet50": (models.resnet50, models.ResNet50_Weights),
            }
            ctor, weight_enum = registry[arch]
            use_bn = pretrained or bool(pretrained_path) or restore_bn
            kwargs = {} if use_bn else {"norm_layer": group_norm}

            if pretrained_path and not restore_bn:
                backbone = ctor(weights=None, **kwargs)
                state = torch.load(Path(pretrained_path).expanduser(), map_location="cpu", weights_only=True)
                backbone.load_state_dict(state, strict=True)
            elif pretrained and not restore_bn:
                backbone = ctor(weights=weight_enum.DEFAULT, **kwargs)
            else:
                backbone = ctor(weights=None, **kwargs)

            self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
            self.pool = backbone.maxpool
            self.stages = nn.ModuleList([backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4])
            self.channels = [64, 256, 512, 1024, 2048] if arch == "resnet50" else [64, 64, 128, 256, 512]
        elif arch == "conv":
            width = int(cfg.get("encoder_width", 32))
            self.channels = [width, width * 2, width * 4, width * 8, width * 8]
            self.stem = ConvNormAct(3, width, stride=2)
            self.pool = nn.Identity()
            self.stages = nn.ModuleList(
                [nn.Sequential(ResidualBlock(a, b, stride=2), ResidualBlock(b, b))
                 for a, b in zip(self.channels[:-1], self.channels[1:])]
            )
            self.freeze_bn = False
        else:
            raise ValueError(f"Unsupported structure encoder architecture: {arch!r}")

        maps = int(cfg.get("structure_channels", 32))
        temp = float(cfg.get("structure_temperature", 1.0))
        self.bottlenecks = nn.ModuleList([StructureBottleneck(c, maps, temp) for c in self.channels])
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, image: Tensor) -> list[Tensor]:
        x = image.expand(-1, 3, -1, -1) if image.shape[1] == 1 else image
        if self.imagenet_normalization:
            x = (x - self.mean) / self.std
        x = self.stem(x)
        pyramid = [self.bottlenecks[0](x)]
        x = self.pool(x)
        for stage, bottleneck in zip(self.stages, self.bottlenecks[1:]):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(stage, x, use_reentrant=False)
            else:
                x = stage(x)
            pyramid.append(bottleneck(x))
        return pyramid


class AppearanceEncoder(nn.Module):
    """Global appearance encoder E_a combining learned features and modality intensity statistics."""

    def __init__(self, in_channels: int, appearance_dim: int = 32, width: int = 32):
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError(f"in_channels must be 1 (ultrasound) or 3 (rgb), got {in_channels}")
        self.in_channels = in_channels
        layers: list[nn.Module] = []
        for cin, cout in zip(
            [in_channels, width, width * 2, width * 4],
            [width, width * 2, width * 4, width * 4],
        ):
            layers.extend([nn.Conv2d(cin, cout, kernel_size=3, stride=2, padding=1), nn.SiLU()])
        self.features = nn.Sequential(*layers)

        # Modality statistics:
        # - Ultrasound (1 ch): 8 depth-bin means/stds + global mean/std + axial/lateral gradients = 20
        # - RGB (3 ch): 3 x (16 4x4 grid means + 16 4x4 grid stds + global mean/std + 2 gradients) = 108
        stats_dim = 20 if in_channels == 1 else 3 * (16 * 2 + 4)
        self.project = nn.Sequential(
            nn.Linear(width * 8 + stats_dim, appearance_dim * 4),
            nn.SiLU(),
            nn.Linear(appearance_dim * 4, appearance_dim),
            nn.LayerNorm(appearance_dim),
        )

    def _statistics(self, image: Tensor) -> Tensor:
        x = image.float()
        if self.in_channels == 1:
            depth_mean = F.adaptive_avg_pool2d(x, (8, 1)).flatten(1)
            depth_sq = F.adaptive_avg_pool2d(x.square(), (8, 1)).flatten(1)
            depth_std = (depth_sq - depth_mean.square()).clamp_min(1e-6).sqrt()
            g_var, g_mean = torch.var_mean(x, dim=(-2, -1), correction=0)
            g_std = (g_var + 1e-6).sqrt()
            axial = (x[..., 1:, :] - x[..., :-1, :]).abs().mean((-2, -1))
            lateral = (x[..., :, 1:] - x[..., :, :-1]).abs().mean((-2, -1))
            stats = torch.cat([depth_mean, depth_std, g_mean, g_std, axial, lateral], dim=1)
        else:
            grid_mean = F.adaptive_avg_pool2d(x, (4, 4)).flatten(1)
            grid_sq = F.adaptive_avg_pool2d(x.square(), (4, 4)).flatten(1)
            grid_std = (grid_sq - grid_mean.square()).clamp_min(1e-6).sqrt()
            g_var, g_mean = torch.var_mean(x, dim=(-2, -1), correction=0)
            g_std = (g_var + 1e-6).sqrt()
            vert = (x[..., 1:, :] - x[..., :-1, :]).abs().mean((-2, -1))
            horiz = (x[..., :, 1:] - x[..., :, :-1]).abs().mean((-2, -1))
            stats = torch.cat([grid_mean, grid_std, g_mean, g_std, vert, horiz], dim=1)
        return stats.to(image.dtype)

    def forward(self, image: Tensor) -> Tensor:
        feat = self.features(image)
        var, mean = torch.var_mean(feat.float(), dim=(-2, -1), correction=0)
        global_feat = torch.cat([mean, (var + 1e-6).sqrt()], dim=1).to(feat.dtype)
        return self.project(torch.cat([global_feat, self._statistics(image)], dim=1))


class AuxSegmentationHead(nn.Module):
    """Lightweight auxiliary segmentation head used only during Stage-1 pretraining."""

    def __init__(self, structure_channels: int, width: int = 64):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(structure_channels, width, kernel_size=1) for _ in range(5)])
        self.refine = nn.Sequential(ResidualBlock(width, width), nn.Conv2d(width, 1, kernel_size=1))

    def forward(self, pyramid: list[Tensor], size: tuple[int, int]) -> Tensor:
        spatial = pyramid[0].shape[-2:]
        fused = sum(
            F.interpolate(lat(feat), size=spatial, mode="bilinear", align_corners=False)
            for feat, lat in zip(pyramid, self.laterals)
        ) / len(pyramid)
        return F.interpolate(self.refine(fused), size=size, mode="bilinear", align_corners=False)


class ModulatedDecoder(nn.Module):
    """Five-scale modulated decoder D reconstructing images from structure pyramid + appearance code."""

    def __init__(self, out_channels: int, structure_channels: int, appearance_dim: int, cfg: dict[str, Any]):
        super().__init__()
        widths = list(cfg.get("decoder_channels", [256, 192, 128, 96, 64]))
        if len(widths) != 5:
            raise ValueError("decoder_channels must contain 5 coarse-to-fine widths.")
        blocks = int(cfg.get("decoder_blocks", 2))
        self.checkpointing = bool(cfg.get("gradient_checkpointing", False))

        self.input_conv = nn.Conv2d(structure_channels, widths[0], kernel_size=3, padding=1)
        self.fusions = nn.ModuleList(
            [nn.Conv2d(widths[i - 1] + structure_channels, widths[i], kernel_size=3, padding=1) for i in range(1, 5)]
        )
        self.stages = nn.ModuleList(
            [nn.ModuleList([ModulatedResidualBlock(w, structure_channels, appearance_dim) for _ in range(blocks)])
             for w in widths]
        )
        self.full_block = ModulatedResidualBlock(widths[-1], structure_channels, appearance_dim)
        self.output_conv = nn.Conv2d(widths[-1], out_channels, kernel_size=3, padding=1)

    def _run_block(self, block: nn.Module, x: Tensor, struct: Tensor, app: Tensor) -> Tensor:
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(block, x, struct, app, use_reentrant=False)
        return block(x, struct, app)

    def forward(self, pyramid: list[Tensor], appearance: Tensor, size: tuple[int, int]) -> Tensor:
        structs = list(reversed(pyramid))
        x = self.input_conv(structs[0])
        for level, (struct, blocks) in enumerate(zip(structs, self.stages)):
            if level > 0:
                x = F.interpolate(x, size=struct.shape[-2:], mode="bilinear", align_corners=False)
                x = self.fusions[level - 1](torch.cat([x, struct], dim=1))
            for block in blocks:
                x = self._run_block(block, x, struct, appearance)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        x = self._run_block(self.full_block, x, structs[-1], appearance)
        return torch.sigmoid(self.output_conv(x))


class ReferenceNetwork(nn.Module):
    """Complete Stage-1 Reference Pretraining model (G_0)."""

    def __init__(
        self,
        model_cfg: dict[str, Any] | None = None,
        modality: str = "ultrasound",
        num_domains: int = 2,
    ):
        super().__init__()
        self.modality = str(modality).lower()
        if self.modality not in ("ultrasound", "rgb"):
            raise ValueError(f"Unsupported modality: {self.modality!r}; expected 'ultrasound' or 'rgb'.")
        self.in_channels = 1 if self.modality == "ultrasound" else 3
        self.perturbation_dim = 5 if self.modality == "ultrasound" else 9
        self.num_domains = int(num_domains)
        self.model_cfg = deepcopy(model_cfg or {})

        self.structure_channels = int(self.model_cfg.get("structure_channels", 32))
        self.appearance_dim = int(self.model_cfg.get("appearance_dim", 32))

        self.structure_encoder = StructureEncoder(self.model_cfg)
        self.appearance_encoder = AppearanceEncoder(
            in_channels=self.in_channels,
            appearance_dim=self.appearance_dim,
            width=int(self.model_cfg.get("appearance_width", 32)),
        )
        self.decoder = ModulatedDecoder(
            out_channels=self.in_channels,
            structure_channels=self.structure_channels,
            appearance_dim=self.appearance_dim,
            cfg=self.model_cfg,
        )

        # Auxiliary Stage-1 regularization heads (frozen / unused at inference)
        self.aux_seg_head = AuxSegmentationHead(
            self.structure_channels,
            width=int(self.model_cfg.get("aux_head_width", 64)),
        )
        self.domain_head = nn.Sequential(
            nn.Linear(self.appearance_dim, self.appearance_dim * 2),
            nn.SiLU(),
            nn.Linear(self.appearance_dim * 2, self.num_domains),
        )
        self.perturbation_head = nn.Sequential(
            nn.Linear(self.appearance_dim, self.appearance_dim * 2),
            nn.SiLU(),
            nn.Linear(self.appearance_dim * 2, self.perturbation_dim),
        )

        # Persistent primary-source reference appearance code r
        self.register_buffer("reference_code", torch.zeros(self.appearance_dim))
        self.register_buffer("reference_ready", torch.tensor(False, dtype=torch.bool))

    def config_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "num_domains": self.num_domains,
            "model": deepcopy(self.model_cfg),
        }

    def encode(self, image: Tensor) -> dict[str, Any]:
        if image.ndim != 4 or image.shape[1] != self.in_channels:
            raise ValueError(f"Expected Bx{self.in_channels}xHxW tensor, got {tuple(image.shape)}")
        if min(image.shape[-2:]) < 32:
            raise ValueError("Input spatial dimensions must be at least 32x32.")
        pyramid = self.structure_encoder(image)
        return {
            "structure": pyramid[1],
            "pyramid": pyramid,
            "appearance": self.appearance_encoder(image),
            "size": (int(image.shape[-2]), int(image.shape[-1])),
        }

    def decode(self, encoded: dict[str, Any], appearance: Tensor | None = None) -> Tensor:
        app = encoded["appearance"] if appearance is None else appearance
        batch = encoded["structure"].shape[0]
        if app.ndim == 1:
            app = app.unsqueeze(0).expand(batch, -1)
        return self.decoder(
            encoded["pyramid"],
            app.to(device=encoded["structure"].device, dtype=encoded["structure"].dtype),
            encoded["size"],
        )

    def predict_aux_seg(self, encoded: dict[str, Any]) -> Tensor:
        return self.aux_seg_head(encoded["pyramid"], encoded["size"])

    def predict_perturbation(self, code_orig: Tensor, code_pert: Tensor) -> Tensor:
        return self.perturbation_head(code_pert - code_orig)

    @torch.no_grad()
    def set_reference(self, code: Tensor) -> None:
        code = torch.as_tensor(code, device=self.reference_code.device, dtype=self.reference_code.dtype)
        if code.shape != (self.appearance_dim,) or not torch.isfinite(code).all():
            raise ValueError(f"Reference code must be a finite ({self.appearance_dim},) tensor.")
        self.reference_code.copy_(code)
        self.reference_ready.fill_(True)

    def forward_reference(self, image: Tensor) -> Tensor:
        if not bool(self.reference_ready):
            raise RuntimeError("Primary-source reference code r is not initialized.")
        return self.decode(self.encode(image), self.reference_code)
