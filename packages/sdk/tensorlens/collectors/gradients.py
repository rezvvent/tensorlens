"""Finite-only eager summaries; ephemeral intermediates never escape capture."""

from __future__ import annotations

from collections import defaultdict
from fnmatch import fnmatchcase
from math import ceil, isfinite
from typing import Any

import numpy as np
import torch

from ..config import MonitorConfig
from ..events import GradientRow, Histogram

_POS = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)
EDGES = tuple(-n for n in reversed(_POS)) + (0.0,) + _POS
FIELDS = ("finite", "zeros", "nan", "inf", "l1", "l2", "max_abs", "mean", "std", "min", "max", "weight_l2")


def number(x: Any) -> float | None:
    try:
        v = float(x)
        return v if isfinite(v) else None
    except (ValueError, TypeError, OverflowError):
        return None


def decorate(row: dict[str, Any], vals: list[float], hist: Histogram | None) -> GradientRow:
    row.update({name: int(v) if i < 4 else number(v) for i, (name, v) in enumerate(zip(FIELDS, vals))})
    if not row["finite"]:
        for name in FIELDS[4:11]:
            row[name] = None
    weight = row["weight_l2"]
    l2 = row["l2"]
    row["grad_weight_ratio"] = number(l2 / weight) if weight and l2 is not None else None
    row["histogram"] = hist
    return GradientRow.model_validate(row)


def _np_stats(row: dict[str, Any], g: torch.Tensor, w: torch.Tensor, bound: int) -> GradientRow:
    flat = np.asarray(g.detach().numpy()).reshape(-1)
    weights = np.asarray(w.detach().numpy()).reshape(-1)
    total = flat.size
    finite = np.isfinite(flat)
    n = int(finite.sum())
    vals = flat if n == total else flat[finite]
    zeros = n - np.count_nonzero(vals)
    nan = int(np.isnan(flat).sum()) if n < total else 0
    inf = total - n - nan
    with np.errstate(over="ignore", invalid="ignore"):
        if n:
            lo, hi = float(vals.min()), float(vals.max())
            scale = max(abs(lo), abs(hi))
            if scale:
                # Scale before accumulating to avoid overflow in squared terms.
                normalized = vals.astype(np.float64, copy=False) / scale
                l1 = np.abs(normalized).sum() * scale
                l2 = np.sqrt(np.sum(normalized * normalized, dtype=np.float64)) * scale
                mean = normalized.mean() * scale
                std = normalized.std() * scale
            else:
                l1 = l2 = mean = std = 0.0
        else:
            lo = hi = scale = l1 = l2 = mean = std = float("nan")
        wmin, wmax = float(weights.min()), float(weights.max())
        wm = max(abs(wmin), abs(wmax))
        if 0 < wm < float("inf"):
            wn = weights.astype(np.float64, copy=False) / wm
            wl2 = np.sqrt(np.sum(wn * wn, dtype=np.float64)) * wm
        else:
            wl2 = wm
    hist = None
    if bound > 0:
        sample = flat[:: max(1, ceil(total / bound))]
        sample = sample[np.isfinite(sample)]
        counts, _ = np.histogram(sample, bins=EDGES)
        hist = Histogram(
            edges=list(EDGES),
            counts=counts.tolist(),
            underflow=int((sample < EDGES[0]).sum()),
            overflow=int((sample > EDGES[-1]).sum()),
            sampled=int(sample.size),
        )
    return decorate(row, [n, zeros, nan, inf, l1, l2, scale, mean, std, lo, hi, wl2], hist)


def _device_vector(
    g: torch.Tensor,
    w: torch.Tensor,
    bound: int,
    edge_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor],
) -> torch.Tensor:
    dtype = torch.float64 if g.dtype == torch.float64 or g.device.type == "cpu" else torch.float32
    x = g.detach().reshape(-1).to(dtype)
    weights = w.detach().reshape(-1).to(dtype)
    mask = torch.isfinite(x)
    finite = torch.where(mask, x, 0)
    n = mask.sum()
    max_abs = finite.abs().max()
    scaled = finite / torch.where(max_abs > 0, max_abs, 1)
    avg = scaled.sum() / n.clamp_min(1)
    std = torch.linalg.vector_norm(torch.where(mask, scaled - avg, 0)) / torch.sqrt(n.clamp_min(1).to(dtype))
    wscale = weights.abs().max()
    wnorm = torch.linalg.vector_norm(weights / torch.where(wscale > 0, wscale, 1)) * wscale
    stats = [
        n,
        (x == 0).sum(),
        x.isnan().sum(),
        x.isinf().sum(),
        scaled.abs().sum() * max_abs,
        torch.linalg.vector_norm(scaled) * max_abs,
        max_abs,
        avg * max_abs,
        std * max_abs,
        torch.where(mask, x, float("inf")).min(),
        torch.where(mask, x, -float("inf")).max(),
        wnorm,
    ]
    packed = torch.stack([x.to(torch.float64) for x in stats])
    if bound <= 0:
        return packed
    sk = (x.device, x.dtype)
    edges = edge_cache.get(sk)
    if edges is None:
        edges = torch.tensor(EDGES, dtype=x.dtype, device=x.device)
        edge_cache[sk] = edges
    sample = x[:: max(1, ceil(x.numel() / bound))].contiguous()
    good = sample.isfinite()
    bucket = torch.bucketize(sample, edges, right=True)
    # Bucket behavior agrees with np.histogram: include the rightmost edge.
    bucket = torch.where(sample == edges[-1], len(EDGES) - 1, bucket)
    bincounts = torch.zeros(len(EDGES) + 1, dtype=torch.int64, device=x.device)
    bincounts.scatter_add_(0, bucket, good.to(torch.int64))
    return torch.cat([packed, bincounts.to(torch.float64)])


def capture(model: torch.nn.Module, cfg: MonitorConfig) -> list[GradientRow]:
    rows: dict[int, GradientRow] = {}
    pending: dict[torch.device, list[tuple[int, dict[str, Any], torch.Tensor]]] = defaultdict(list)
    edges: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
    index = 0
    with torch.no_grad():
        for name, p in model.named_parameters(remove_duplicate=True):
            if not any(fnmatchcase(name, f) for f in cfg.include) or any(
                fnmatchcase(name, f) for f in cfg.exclude
            ):
                continue
            if index >= cfg.max_layers:
                break
            key, index = index, index + 1
            base: dict[str, Any] = dict(
                name=(name or "(parameter)")[:512],
                numel=p.numel(),
                shape=list(p.shape),
                dtype=str(p.dtype).removeprefix("torch."),
                device=str(p.device),
            )
            g = p.grad
            status = (
                "frozen"
                if not p.requires_grad
                else "empty"
                if p.numel() == 0
                else "missing"
                if g is None
                else None
            )
            if status is None and (
                g.layout != torch.strided or not g.is_floating_point() or g.device.type not in ("cpu", "cuda")
            ):
                status = "unsupported"
            if status is not None:
                rows[key] = GradientRow(**base, status=status)
                continue
            base["status"] = "measured"
            try:
                if g.device.type == "cpu" and g.dtype not in (torch.bfloat16,):
                    try:
                        rows[key] = _np_stats(base, g, p, cfg.histogram_samples)
                        continue
                    except (TypeError, RuntimeError):
                        pass
                vec = _device_vector(g, p, cfg.histogram_samples, edges)
                pending[g.device].append((key, base, vec))
            except Exception:
                base["status"] = "unsupported"
                rows[key] = GradientRow(**base)
        for group in pending.values():
            try:
                vectors = torch.stack([v for _, _, v in group]).cpu().tolist()
                for (key, base, _), vals in zip(group, vectors):
                    cs = [int(x) for x in vals[len(FIELDS) :]]
                    hist = (
                        None
                        if not cs
                        else Histogram(
                            edges=list(EDGES),
                            counts=cs[1:-1],
                            underflow=cs[0],
                            overflow=cs[-1],
                            sampled=sum(cs),
                        )
                    )
                    rows[key] = decorate(base, vals[: len(FIELDS)], hist)
            except Exception:
                for key, base, _ in group:
                    base["status"] = "unsupported"
                    rows[key] = GradientRow(**base)
    return [rows[k] for k in sorted(rows)]
