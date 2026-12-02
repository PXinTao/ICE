"""Stage-1 reference-pretraining losses and Stage-2 frozen-expert calibration losses."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from .perturbations import apply_appearance_perturbation


def round8_ste(image: Tensor) -> Tensor:
    """Straight-through 8-bit quantization simulating image-space handoff to frozen experts."""
    val = image.float().clamp(0.0, 1.0)
    quant = (val * 255.0).round() / 255.0
    return val + (quant - val).detach()


def masked_mean(value: Tensor, region: Tensor | None = None) -> Tensor:
    if region is None:
        return value.mean()
    mask = torch.broadcast_to(region.to(device=value.device, dtype=value.dtype), value.shape)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def sobel_magnitude(image: Tensor) -> Tensor:
    x = image.float()
    kx = x.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 8.0
    kx = kx.expand(x.shape[1], -1, -1, -1)
    with torch.autocast(device_type=x.device.type, enabled=False):
        pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(pad, kx, groups=x.shape[1])
        gy = F.conv2d(pad, kx.transpose(-1, -2), groups=x.shape[1])
    return (gx.square() + gy.square() + 1e-8).sqrt()


def multiscale_edge_loss(image: Tensor, reference: Tensor, levels: int = 3) -> Tensor:
    terms = []
    a, b = image, reference
    for _ in range(levels):
        terms.append(F.l1_loss(sobel_magnitude(a), sobel_magnitude(b)))
        if min(a.shape[-2:]) < 8:
            break
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return torch.stack(terms).mean()


def _ssim_pair(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    size = min(11, x.shape[-2], x.shape[-1])
    if size % 2 == 0:
        size -= 1
    coords = torch.arange(size, device=x.device, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-coords.square() / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).view(1, 1, size, size).expand(x.shape[1], -1, -1, -1)

    def _filt(z: Tensor) -> Tensor:
        with torch.autocast(device_type=z.device.type, enabled=False):
            return F.conv2d(z.float(), win, groups=z.shape[1])

    mx, my = _filt(x), _filt(y)
    cx, cy = x - x.mean(dim=(-2, -1), keepdim=True), y - y.mean(dim=(-2, -1), keepdim=True)
    cmx, cmy = _filt(cx), _filt(cy)
    vx = (_filt(cx.square()) - cmx.square()).clamp_min(0.0)
    vy = (_filt(cy.square()) - cmy.square()).clamp_min(0.0)
    cov = _filt(cx * cy) - cmx * cmy
    contrast = (2.0 * cov + 0.03 ** 2) / (vx + vy + 0.03 ** 2)
    luminance = (2.0 * mx * my + 0.01 ** 2) / (mx.square() + my.square() + 0.01 ** 2)
    return (luminance * contrast).mean(dim=(1, 2, 3)), contrast.mean(dim=(1, 2, 3))


def multiscale_ssim_loss(image: Tensor, reference: Tensor, levels: int = 4) -> Tensor:
    x, y = image.float(), reference.float()
    max_levels = max(1, min(5, int(levels), int(math.log2(max(4, min(x.shape[-2:])))) - 1))
    base_w = x.new_tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])[:max_levels]
    weights = base_w / base_w.sum()
    terms = []
    for scale in range(max_levels):
        ssim, contrast = _ssim_pair(x, y)
        terms.append((ssim if scale == max_levels - 1 else contrast).clamp_min(1e-6))
        if scale != max_levels - 1:
            x, y = F.avg_pool2d(x, 2, ceil_mode=True), F.avg_pool2d(y, 2, ceil_mode=True)
    return 1.0 - torch.prod(torch.stack(terms, dim=1) ** weights[None, :], dim=1).mean()


def dice_loss_per_sample(logits: Tensor, target: Tensor, region: Tensor | None = None) -> Tensor:
    prob, tgt = logits.float().sigmoid(), target.float()
    if region is not None:
        r = region.float()
        prob, tgt = prob * r, tgt * r
    dims = tuple(range(1, logits.ndim))
    num = 2.0 * (prob * tgt).sum(dim=dims)
    den = prob.sum(dim=dims) + tgt.sum(dim=dims)
    return 1.0 - (num + 1.0) / (den + 1.0)


def segmentation_loss_per_sample(
    logits: Tensor,
    target: Tensor,
    region: Tensor | None = None,
    boundary_weight: float = 0.0,
) -> Tensor:
    z, y = logits.float(), target.float()
    bce_map = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    if region is not None:
        r = torch.broadcast_to(region.float(), bce_map.shape)
        dims = tuple(range(1, bce_map.ndim))
        bce = (bce_map * r).sum(dim=dims) / r.sum(dim=dims).clamp_min(1.0)
    else:
        bce = bce_map.flatten(1).mean(dim=1)
    loss = bce + dice_loss_per_sample(z, y, region)
    if boundary_weight > 0.0:
        edge_diff = (sobel_magnitude(z.sigmoid()) - sobel_magnitude(y)).abs()
        if region is not None:
            r = torch.broadcast_to(region.float(), edge_diff.shape)
            dims = tuple(range(1, edge_diff.ndim))
            b_loss = (edge_diff * r).sum(dim=dims) / r.sum(dim=dims).clamp_min(1.0)
        else:
            b_loss = edge_diff.flatten(1).mean(dim=1)
        loss = loss + float(boundary_weight) * b_loss
    return loss


def masked_segmentation_loss(
    logits: Tensor,
    target: Tensor,
    valid: Tensor | None = None,
    region: Tensor | None = None,
    boundary_weight: float = 0.1,
) -> Tensor:
    if valid is None:
        return segmentation_loss_per_sample(logits, target, region, boundary_weight).mean()
    v = valid.to(device=logits.device, dtype=torch.bool).reshape(-1)
    if not bool(v.any()):
        return logits.sum() * 0.0
    r = region[v] if region is not None else None
    return segmentation_loss_per_sample(logits[v], target[v], r, boundary_weight).mean()


def pyramid_consistency(left: list[Tensor], right: list[Tensor], flip: bool = False) -> Tensor:
    terms = []
    for a, b in zip(left, right):
        if flip:
            b = b.flip(-1)
        scale = a.shape[1]
        terms.append(
            0.5 * (
                F.smooth_l1_loss(a.float() * scale, b.detach().float() * scale)
                + F.smooth_l1_loss(b.float() * scale, a.detach().float() * scale)
            )
        )
    return torch.stack(terms).mean()


def supervised_style_contrastive(codes: Tensor, domains: Tensor, temperature: float = 0.2) -> Tensor:
    if len(codes) < 2:
        return codes.sum() * 0.0
    z = F.normalize(codes.float(), dim=1)
    scores = (z @ z.T) / temperature
    diag = torch.eye(len(z), device=z.device, dtype=torch.bool)
    pos = domains[:, None].eq(domains[None, :]) & ~diag
    usable = pos.any(dim=1)
    if not bool(usable.any()):
        return codes.sum() * 0.0
    log_prob = scores - torch.logsumexp(scores.masked_fill(diag, -1e4), dim=1, keepdim=True)
    return (-(log_prob * pos).sum(dim=1) / pos.sum(dim=1).clamp_min(1))[usable].mean()


def stage1_objective(
    model,
    batch: dict[str, Any],
    cfg: dict[str, Any],
    step: int,
) -> tuple[Tensor, dict[str, float]]:
    """Composite Stage-1 reference-pretraining objective."""
    image = batch["image"]
    mask = batch["mask"]
    mask_valid = batch["mask_valid"]
    domains = batch["domain_id"]
    region = batch.get("valid_region")

    s1 = cfg["stage1"]
    w = s1["loss"]
    encoded = model.encode(image)
    recon = model.decode(encoded)
    zero = recon.sum() * 0.0

    terms: dict[str, Tensor] = {
        "reconstruction": masked_mean((recon - image).abs(), region),
        "ssim": multiscale_ssim_loss(recon, image) if w.get("ssim", 0.0) else zero,
        "edge": multiscale_edge_loss(recon, image) if w.get("edge", 0.0) else zero,
        "aux_seg": masked_segmentation_loss(
            model.predict_aux_seg(encoded), mask, mask_valid, region, boundary_weight=0.1
        ),
        "domain": F.cross_entropy(model.domain_head(encoded["appearance"]).float(), domains),
        "style_contrastive": (
            supervised_style_contrastive(encoded["appearance"], domains)
            if w.get("style_contrastive", 0.0)
            else zero
        ),
    }

    std = encoded["structure"].float().flatten(2).var(dim=-1, correction=0).add(1e-8).sqrt()
    terms["structure_variance"] = F.relu(0.005 - std).mean()

    warmup = int(s1.get("consistency_warmup", 500))
    ramp_steps = int(s1.get("consistency_ramp", 1500))
    ramp = min(1.0, max(0.0, (step - warmup) / max(1, ramp_steps)))

    if ramp > 0.0:
        strength = float(s1.get("perturbation_strength", 1.0))
        perturbed, pert_params = apply_appearance_perturbation(image, model.modality, strength=strength)
        enc_pert = model.encode(perturbed)

        terms["paired_structure"] = pyramid_consistency(encoded["pyramid"], enc_pert["pyramid"])
        pert_pred = model.predict_perturbation(encoded["appearance"], enc_pert["appearance"])
        terms["perturbation"] = F.smooth_l1_loss(pert_pred.float(), pert_params.float())
        cross_rec = model.decode(encoded, enc_pert["appearance"])
        terms["cross_recon"] = masked_mean((cross_rec - perturbed).abs(), region)

        common_app = encoded["appearance"].detach().mean(dim=0)
        terms["canonical_invariance"] = masked_mean(
            (model.decode(encoded, common_app) - model.decode(enc_pert, common_app)).abs(), region
        )

        # Appearance swap + cycle reconstruction
        donor = encoded["appearance"].roll(1, dims=0)
        swapped = model.decode(encoded, donor)
        enc_swap = model.encode(swapped)
        terms["swap_structure"] = pyramid_consistency(enc_swap["pyramid"], encoded["pyramid"])
        terms["swap_appearance"] = F.smooth_l1_loss(enc_swap["appearance"].float(), donor.detach().float())
        terms["swap_seg"] = masked_segmentation_loss(
            model.predict_aux_seg(enc_swap), mask, mask_valid, region, boundary_weight=0.1
        )
        cycle_rec = model.decode(enc_swap, encoded["appearance"])
        terms["swap_cycle"] = masked_mean((cycle_rec - image).abs(), region)

        # Horizontal flip equivariance
        enc_flip = model.encode(image.flip(-1))
        terms["geometry"] = pyramid_consistency(encoded["pyramid"], enc_flip["pyramid"], flip=True)

    fixed_keys = {
        "reconstruction", "ssim", "edge", "aux_seg",
        "domain", "style_contrastive", "structure_variance",
    }
    total = sum(
        float(w.get(k, 0.0)) * val.float() * (1.0 if k in fixed_keys else ramp)
        for k, val in terms.items()
    )
    metrics = {k: float(v.detach()) for k, v in terms.items()}
    metrics["ramp"] = ramp
    metrics["total"] = float(total.detach())
    return total, metrics


def stage2_expert_objective(
    expert,
    corrected: Tensor,
    raw_image: Tensor,
    mask: Tensor,
    region: Tensor | None,
    s2_cfg: dict[str, Any],
) -> tuple[Tensor, dict[str, float]]:
    """Differentiable Stage-2 task feedback loss through a single frozen expert."""
    harm_w = float(s2_cfg.get("harm_weight", 0.50))
    content_w = float(s2_cfg.get("content_weight", 0.10))
    image_w = float(s2_cfg.get("image_weight", 0.10))
    boundary_w = float(s2_cfg.get("boundary_weight", 0.10))

    with torch.autocast(device_type=raw_image.device.type, enabled=False):
        with torch.no_grad():
            raw_logits = expert(round8_ste(raw_image).float())
            raw_task = segmentation_loss_per_sample(raw_logits, mask, region, boundary_w)

        corr_logits = expert(round8_ste(corrected).float())
        curr_task = segmentation_loss_per_sample(corr_logits, mask, region, boundary_w)
        harm = F.relu(curr_task - raw_task)

        edge_diff = (sobel_magnitude(corrected) - sobel_magnitude(raw_image)).abs()
        pix_diff = (corrected.float() - raw_image.float()).abs()
        if region is not None:
            r = torch.broadcast_to(region.float(), pix_diff.shape)
            dims = tuple(range(1, pix_diff.ndim))
            edge_term = (edge_diff * r).sum(dim=dims) / r.sum(dim=dims).clamp_min(1.0)
            pix_term = (pix_diff * r).sum(dim=dims) / r.sum(dim=dims).clamp_min(1.0)
        else:
            edge_term = edge_diff.flatten(1).mean(dim=1)
            pix_term = pix_diff.flatten(1).mean(dim=1)

        content_term = edge_term + image_w * pix_term
        loss = (curr_task + harm_w * harm + content_w * content_term).mean()

    return loss, {
        "task": float(curr_task.detach().mean()),
        "raw_task": float(raw_task.mean()),
        "harm": float(harm.detach().mean()),
        "content": float(content_term.detach().mean()),
        "total": float(loss.detach()),
    }
