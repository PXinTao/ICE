"""Stage-2 & Inference ICE Corrector: frozen E_s / E_a / r + trainable decoder D and adaptive gate alpha(x)."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from .reference_net import ReferenceNetwork


class ICECorrector(nn.Module):
    """Input Corrector for Many Frozen Experts (ICE).

    Given an input image x, computes the reference-rendered candidate:
        x_hat = D(E_s(x), r)
    and blends it with the original input via an input-adaptive scalar gate alpha(x):
        G(x) = (1 - alpha(x)) * x + alpha(x) * x_hat

    During Stage-2 calibration, E_s, E_a, r, and all Stage-1 auxiliary heads stay frozen;
    only the shared decoder D and the gate MLP are updated.
    """

    def __init__(self, base: ReferenceNetwork, gate_init: float = 0.10):
        super().__init__()
        if not (0.0 < gate_init < 1.0):
            raise ValueError("gate_init must lie strictly in (0, 1).")
        self.base = base
        self.gate_init = float(gate_init)
        self.appearance_dim = base.appearance_dim
        self.structure_channels = base.structure_channels

        # Freeze everything in Stage-1 base except the shared decoder D
        self.base.requires_grad_(False)
        self.base.zero_grad(set_to_none=True)
        self.base.decoder.requires_grad_(True)

        # Gate MLP takes [E_a(x), GAP(E_s(x)), r] -> scalar alpha(x) in (0, 1)
        gate_in = 2 * self.appearance_dim + self.structure_channels
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.gate[-1].weight, std=1e-3)
        nn.init.constant_(self.gate[-1].bias, math.log(self.gate_init / (1.0 - self.gate_init)))

        anchor = next(base.parameters())
        self.gate.to(device=anchor.device, dtype=anchor.dtype)
        self.train(self.training)

    @property
    def modality(self) -> str:
        return self.base.modality

    @property
    def in_channels(self) -> int:
        return self.base.in_channels

    @property
    def reference_code(self) -> Tensor:
        return self.base.reference_code

    def config_dict(self) -> dict[str, Any]:
        return {**self.base.config_dict(), "gate_init": self.gate_init}

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen encoders & auxiliary heads strictly in eval mode (frozen BN stats)
        self.base.eval()
        self.base.decoder.train(mode)
        self.gate.train(mode)
        return self

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        return (*self.base.decoder.parameters(), *self.gate.parameters())

    def forward(self, image: Tensor, return_details: bool = False) -> Tensor | dict[str, Tensor]:
        if not bool(self.base.reference_ready):
            raise RuntimeError("Stage-1 reference code r must be set before running ICECorrector.")
        self.base.structure_encoder.eval()
        self.base.appearance_encoder.eval()

        encoded = self.base.encode(image)
        candidate = self.base.decode(encoded, self.base.reference_code)

        pooled_struct = encoded["structure"].mean(dim=(-2, -1))
        ref_expanded = self.base.reference_code.to(
            device=encoded["appearance"].device, dtype=encoded["appearance"].dtype
        ).unsqueeze(0).expand(image.shape[0], -1)
        gate_feat = torch.cat([encoded["appearance"], pooled_struct, ref_expanded], dim=1)
        alpha = self.gate(gate_feat).sigmoid().view(image.shape[0], 1, 1, 1)

        corrected = (1.0 - alpha) * image + alpha * candidate
        if return_details:
            return {"image": corrected, "alpha": alpha, "candidate": candidate}
        return corrected
