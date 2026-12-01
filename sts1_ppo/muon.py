"""Muon optimizer for 2-D hidden weights, ported from AlphaDefect."""

from collections import defaultdict
import torch
from torch import nn


def select(net: nn.Module, min_dim: int = 64) -> list[tuple[str, nn.Parameter, int]]:
    """Select hidden 2-D weight matrices (splitting MultiheadAttention in_proj_weight into Q/K/V)."""
    last = set()
    for mn, m in net.named_modules():
        if isinstance(m, nn.Sequential):
            lins = [f'{mn}.{cn}' if mn else cn for cn, c in m.named_children() if isinstance(c, nn.Linear)]
            if lins:
                last.add(lins[-1])
    out = []
    for mn, m in net.named_modules():
        if isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None and m.in_proj_weight.requires_grad:
            out.append((f'{mn}.in_proj_weight', m.in_proj_weight, 3))
        elif (isinstance(m, nn.Linear) and mn not in last and min(m.weight.shape) >= min_dim
              and m.weight.requires_grad and not mn.startswith('future_')):
            out.append((f'{mn}.weight', m.weight, 1))
    return out


def orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization (Jordan et al. 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if g.device.type == 'cuda' else g.float()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class Muon:
    def __init__(self, items: list[tuple[str, nn.Parameter, int]], lr: float, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, rms: float = 0.2):
        self.items = items
        self.params = [p for _, p, _ in items]
        self.lr, self.momentum, self.nesterov, self.ns_steps, self.rms = lr, momentum, nesterov, ns_steps, rms
        self.buf = {n: torch.zeros_like(p, dtype=torch.float32) for n, p, _ in items}
        self.by_shape: dict[tuple[int, int], list[tuple[str, nn.Parameter, int]]] = defaultdict(list)
        for n, p, k in items:
            self.by_shape[(p.shape[0] // k, p.shape[1])].append((n, p, k))

    @torch.no_grad()
    def step(self, ok: torch.Tensor) -> None:
        mu = self.momentum
        okf = ok.float()
        for (m, n), its in self.by_shape.items():
            its = [x for x in its if x[1].grad is not None]
            if not its:
                continue
            us = []
            for name, p, k in its:
                g = torch.nan_to_num(p.grad.float(), nan=0.0, posinf=0.0, neginf=0.0)
                buf = self.buf[name]
                buf.lerp_(g, okf * (1.0 - mu))
                us.append((g.lerp(buf, mu) if self.nesterov else buf).view(k, m, n))
            o = orthogonalize(torch.cat(us), self.ns_steps)
            step = okf * (-self.lr * self.rms * max(m, n) ** 0.5)
            off = 0
            for _, p, k in its:
                p.add_(o[off:off + k].reshape(p.shape).to(p.dtype) * step)
                off += k

    def state_dict(self) -> dict:
        return {'buf': {n: b.detach().cpu() for n, b in self.buf.items()},
                'lr': self.lr, 'momentum': self.momentum}

    def load_state_dict(self, sd: dict) -> int:
        n_ok = 0
        for n, b in (sd.get('buf') or {}).items():
            if n in self.buf and self.buf[n].shape == b.shape:
                self.buf[n].copy_(b.to(self.buf[n].device))
                n_ok += 1
        return n_ok
