"""Generic FrozenExpert plugin interface for Stage-2 calibration and evaluation.

ICE never modifies expert weights or inference pipelines. To plug in any external
frozen segmentation model (CNN, Transformer, Mamba, foundation model, etc.), wrap it
in a subclass of ``FrozenExpert`` or use ``TorchModuleExpert`` / ``--experts module:factory``.
"""
from __future__ import annotations

import importlib
from typing import Callable, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class FrozenExpert(nn.Module):
    """Abstract adapter for a frozen segmentation / saliency predictor.

    Subclasses should keep all expert parameters frozen (``requires_grad_(False)``)
    and ``eval()`` mode active while keeping the forward pass differentiable with
    respect to the input image tensor ``image`` in ``[0, 1]``.
    """

    def __init__(self, name: str, input_size: int | tuple[int, int] | None = None):
        super().__init__()
        self.name = str(name)
        if isinstance(input_size, int):
            self.input_size: tuple[int, int] | None = (input_size, input_size)
        else:
            self.input_size = input_size

    def freeze(self) -> "FrozenExpert":
        self.requires_grad_(False)
        self.eval()
        return self

    def train(self, mode: bool = True):
        # A frozen expert always stays in eval() mode (BatchNorm/Dropout locked).
        super().train(False)
        return self

    def preprocess(self, image: Tensor) -> Tensor:
        """Transform a BxCxHxW image in [0, 1] into the expert's native input format."""
        x = image
        if self.input_size is not None and tuple(x.shape[-2:]) != self.input_size:
            x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return x

    def forward_logits(self, x: Tensor) -> Tensor:
        """Return Bx1xH'xW' foreground segmentation logits (differentiable w.r.t. x)."""
        raise NotImplementedError

    def forward(self, image: Tensor) -> Tensor:
        """Run expert preprocessing -> frozen forward -> resize logits back to input size."""
        orig_size = (int(image.shape[-2]), int(image.shape[-1]))
        logits = self.forward_logits(self.preprocess(image))
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        if logits.shape[1] > 1:
            # Default binary foreground logit for 2-class models: foreground - background
            logits = logits[:, 1:2] - logits[:, 0:1]
        if tuple(logits.shape[-2:]) != orig_size:
            logits = F.interpolate(logits, size=orig_size, mode="bilinear", align_corners=False)
        return logits


class TorchModuleExpert(FrozenExpert):
    """Ready-to-use wrapper for any standard PyTorch nn.Module or TorchScript checkpoint.

    Example:
        expert = TorchModuleExpert(
            name="my_unet",
            model=loaded_unet,
            input_size=256,
            in_channels=3,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
    """

    def __init__(
        self,
        name: str,
        model: nn.Module,
        input_size: int | tuple[int, int] | None = None,
        in_channels: int | None = None,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        output_is_prob: bool = False,
        output_selector: Callable[[object], Tensor] | None = None,
    ):
        super().__init__(name=name, input_size=input_size)
        self.model = model
        self.in_channels = in_channels
        self.output_is_prob = bool(output_is_prob)
        self.output_selector = output_selector
        if mean is not None and std is not None:
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))
        else:
            self.mean = None
            self.std = None
        self.freeze()

    def preprocess(self, image: Tensor) -> Tensor:
        x = super().preprocess(image)
        if self.in_channels == 3 and x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        elif self.in_channels == 1 and x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
        if self.mean is not None and self.std is not None:
            x = (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)
        return x

    def forward_logits(self, x: Tensor) -> Tensor:
        out = self.model(x)
        if self.output_selector is not None:
            out = self.output_selector(out)
        elif isinstance(out, (tuple, list)):
            out = out[0]
        elif isinstance(out, dict):
            for key in ("logits", "out", "pred", "mask"):
                if key in out:
                    out = out[key]
                    break
        if self.output_is_prob:
            out = torch.logit(out.float().clamp(1e-6, 1.0 - 1e-6))
        return out


class DemoConvExpert(FrozenExpert):
    """Tiny built-in dummy expert strictly for smoke-testing the Stage-2 / evaluation pipeline."""

    def __init__(self, name: str = "demo_expert", in_channels: int = 1, seed: int = 0):
        super().__init__(name=name, input_size=None)
        gen = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1),
        )
        for p in self.net.parameters():
            nn.init.normal_(p, mean=0.0, std=0.1, generator=gen)
        self.freeze()

    def forward_logits(self, x: Tensor) -> Tensor:
        return self.net(x)


def load_expert_spec(spec: str, device: torch.device) -> FrozenExpert:
    """Load an expert from a specification string:

    Supported formats:
      1. ``torchscript:/path/to/model.ts`` (or ``name=torchscript:/path/to/model.ts``)
      2. ``python.module.path:factory_fn`` (e.g. ``my_experts:build_unet``)
         where ``factory_fn()`` returns a ``FrozenExpert`` instance.
      3. ``demo:ultrasound`` or ``demo:rgb`` (for pipeline verification only).
    """
    if "=" in spec and not spec.startswith(("torchscript:", "demo:")):
        alias, body = spec.split("=", 1)
    else:
        alias, body = None, spec

    if body.startswith("demo:"):
        mode = body.split(":", 1)[1].strip().lower()
        in_ch = 1 if mode == "ultrasound" else 3
        name = alias or f"demo_{mode}"
        expert: FrozenExpert = DemoConvExpert(name=name, in_channels=in_ch, seed=abs(hash(name)) % 10000)
    elif body.startswith("torchscript:"):
        path = body.split(":", 1)[1]
        mod = torch.jit.load(path, map_location="cpu")
        expert = TorchModuleExpert(name=alias or path, model=mod)
    elif ":" in body:
        mod_path, fn_name = body.rsplit(":", 1)
        module = importlib.import_module(mod_path)
        obj = getattr(module, fn_name)
        expert = obj() if callable(obj) else obj
        if not isinstance(expert, FrozenExpert):
            raise TypeError(f"{body} must return a FrozenExpert instance, got {type(expert).__name__}.")
        if alias:
            expert.name = alias
    else:
        raise ValueError(
            f"Invalid expert spec {spec!r}. Use 'module:factory_fn', 'torchscript:/path.ts', or 'demo:ultrasound'."
        )

    expert.freeze().to(device)
    if any(p.requires_grad for p in expert.parameters()):
        raise RuntimeError(f"Expert {expert.name!r} still has trainable parameters after freeze().")
    return expert


def load_experts(specs: Sequence[str], device: torch.device) -> list[FrozenExpert]:
    if not specs:
        raise ValueError("Provide at least one frozen expert specification via --experts.")
    return [load_expert_spec(s, device) for s in specs]
