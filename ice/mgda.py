"""Exact Multiple-Gradient Descent Algorithm (MGDA) in full shared-parameter space."""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

import torch
from torch import Tensor, nn


@torch.no_grad()
def min_norm_weights(gram: Tensor, max_fw_iters: int = 200) -> Tensor:
    """Solve min_{w in simplex} w^T G w for a symmetric PSD gradient Gram matrix G.

    Uses exact closed-form face enumeration for K <= 3 experts (with KKT verification),
    and exact-line-search Frank-Wolfe for K > 3 experts.
    """
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.shape[0] < 1:
        raise ValueError(f"Expected square KxK Gram matrix with K >= 1, got {tuple(gram.shape)}")
    g = gram.double()
    if not torch.isfinite(g).all():
        raise FloatingPointError("Non-finite gradient Gram matrix.")
    scale = float(g.abs().max())
    n = g.shape[0]
    if scale == 0.0 or n == 1:
        return g.new_full((n,), 1.0 / n)

    g = 0.5 * (g + g.T) / scale
    if n <= 3:
        candidates = list(torch.eye(n, device=g.device, dtype=g.dtype).unbind())
        for i, j in combinations(range(n), 2):
            denom = g[i, i] + g[j, j] - 2.0 * g[i, j]
            t = ((g[j, j] - g[i, j]) / denom).clamp(0.0, 1.0) if denom > 1e-14 else g.new_tensor(0.5)
            w = g.new_zeros(n)
            w[i], w[j] = t, 1.0 - t
            candidates.append(w)
        if n == 3:
            basis = torch.cat((torch.eye(2, device=g.device, dtype=g.dtype), -g.new_ones(1, 2)))
            origin = g.new_zeros(3)
            origin[-1] = 1.0
            hess, lin = basis.T @ g @ basis, basis.T @ g @ origin
            z = -(torch.linalg.pinv(hess, rtol=1e-13, hermitian=True) @ lin)
            w = origin + basis @ z
            if float((hess @ z + lin).abs().max()) < 1e-10 and float(w.min()) >= -1e-10:
                w = w.clamp_min(0.0)
                candidates.append(w / w.sum())
        candidates.append(g.new_full((n,), 1.0 / n))
        cand_mat = torch.stack(candidates)
        vals = torch.einsum("ki,ij,kj->k", cand_mat, g, cand_mat)
        tied = torch.nonzero((vals - vals.min()).abs() <= 1e-13).flatten()
        best = cand_mat[tied[cand_mat[tied].square().sum(dim=1).argmin()]]
        return best

    # Frank-Wolfe with exact 1D line search for K > 3 experts
    w = g.new_full((n,), 1.0 / n)
    for _ in range(max_fw_iters):
        grad_w = g @ w
        idx = int(grad_w.argmin())
        e_idx = g.new_zeros(n)
        e_idx[idx] = 1.0
        d = e_idx - w
        denom = float(d @ g @ d)
        if denom <= 1e-14:
            break
        gamma = float((-(w @ g @ d)) / denom)
        gamma = max(0.0, min(1.0, gamma))
        w = w + gamma * d
        if gamma < 1e-9:
            break
    w = w.clamp_min(0.0)
    return w / w.sum()


class MGDAGradientAccumulator:
    """Accumulates per-expert gradients across microbatches and assigns the MGDA update."""

    def __init__(self, parameters: Sequence[nn.Parameter], num_experts: int, grad_accum: int = 1):
        self.parameters = tuple(parameters)
        self.num_experts = int(num_experts)
        self.grad_accum = int(grad_accum)
        self.buffers = [
            [torch.zeros_like(p, dtype=torch.float32) for p in self.parameters]
            for _ in range(self.num_experts)
        ]
        self.counts = [0] * self.num_experts

    def add(self, expert_idx: int, loss: Tensor, retain_graph: bool = False) -> None:
        grads = torch.autograd.grad(
            loss, self.parameters, retain_graph=retain_graph, allow_unused=False
        )
        with torch.no_grad():
            for dst, g in zip(self.buffers[expert_idx], grads):
                if not torch.isfinite(g).all():
                    raise FloatingPointError(f"Non-finite gradient from expert index {expert_idx}.")
                dst.add_(g.float(), alpha=1.0 / self.grad_accum)
        self.counts[expert_idx] += 1

    @torch.no_grad()
    def assign(self) -> dict[str, list[float]]:
        if any(c != self.grad_accum for c in self.counts):
            raise RuntimeError(
                f"Expected each expert to accumulate {self.grad_accum} microbatches, got {self.counts}."
            )
        device = self.parameters[0].device
        gram = torch.zeros(self.num_experts, self.num_experts, device=device, dtype=torch.float64)
        for i in range(self.num_experts):
            for j in range(i, self.num_experts):
                val = sum(
                    (a.double() * b.double()).sum()
                    for a, b in zip(self.buffers[i], self.buffers[j])
                )
                gram[i, j] = val
                gram[j, i] = val

        weights = min_norm_weights(gram)
        for p_idx, param in enumerate(self.parameters):
            combined = torch.zeros_like(param, dtype=torch.float32)
            for e_idx in range(self.num_experts):
                combined.add_(self.buffers[e_idx][p_idx], alpha=float(weights[e_idx]))
            param.grad = combined.to(param.dtype)

        norms = gram.diag().clamp_min(0.0).sqrt()
        return {
            "weights": [round(float(v), 4) for v in weights.cpu()],
            "grad_norms": [round(float(v), 4) for v in norms.cpu()],
        }

    def clear(self) -> None:
        for buf_list in self.buffers:
            for buf in buf_list:
                buf.zero_()
        self.counts = [0] * self.num_experts
