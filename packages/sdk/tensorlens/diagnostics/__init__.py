"""Interpretable local rules, not an external AI service."""

from __future__ import annotations

from collections import defaultdict, deque
from statistics import median
from threading import RLock
from time import monotonic

from ..config import DiagnosticConfig
from ..events import DiagnosticPayload, GradientRow, HardwareStatsPayload


class DiagnosticsEngine:
    def __init__(self, cfg: DiagnosticConfig) -> None:
        self.cfg = cfg
        self._timings: deque[float] = deque(maxlen=32)
        self._last: dict[tuple[str, str | None], tuple[int | None, float]] = {}
        self._count: defaultdict[tuple[str, str | None], int] = defaultdict(int)
        self._lock = RLock()

    def _emit(
        self, step: int | None, code: str, layer: str | None = None, **kwargs: object
    ) -> DiagnosticPayload | None:
        pair = (code, layer)
        now = monotonic()
        old = self._last.get(pair)
        if old is not None:
            last_step, at = old
            if step is not None and last_step is not None:
                if step - last_step < self.cfg.cooldown_steps:
                    return None
            elif now - at < 30:
                return None
        self._last[pair] = (step, now)
        return DiagnosticPayload(code=code, layer=layer, **kwargs)

    def scalars(
        self, step: int, names: list[str], duration: float | None = None, split: str = "train"
    ) -> list[DiagnosticPayload]:
        out: list[DiagnosticPayload] = []

        def add(d: DiagnosticPayload | None) -> None:
            if d is not None:
                out.append(d)

        with self._lock:
            for metric in names:
                if metric in ("loss", "val_loss", "validation_loss"):
                    add(
                        self._emit(
                            step,
                            "nonfinite_loss",
                            metric if metric != "loss" else None,
                            severity="error",
                            observed=None,
                            expected="Finite loss (not NaN or ±Inf)",
                            explanation="The training/validation call supplied a NaN or infinite loss.",
                            confidence=1.0,
                            suggested_action="Inspect the failing input batch, loss math, AMP and learning rate before continuing.",
                            context={"metric": metric, "split": split},
                        )
                    )
                    break
            if duration is not None and duration > 0 and split == "train":
                baseline = median(self._timings) if len(self._timings) >= 8 else None
                if baseline and step >= self.cfg.warmup_steps:
                    self._count["training_slowdown", None] = (
                        self._count["training_slowdown", None] + 1
                        if duration > baseline * self.cfg.slowdown_factor
                        else 0
                    )
                    if self._count["training_slowdown", None] >= max(3, self.cfg.consecutive):
                        add(
                            self._emit(
                                step,
                                "training_slowdown",
                                severity="warning",
                                observed=duration,
                                expected=f"Step under {self.cfg.slowdown_factor:g}× recent median",
                                explanation="Several optimizer steps are slower than this run's recent baseline.",
                                confidence=0.68,
                                suggested_action="Check input loading, other processes, I/O and GPU utilization.",
                                context={
                                    "baseline_ms": baseline,
                                    "units": "ms",
                                    "threshold_ms": baseline * self.cfg.slowdown_factor,
                                },
                            )
                        )
                self._timings.append(duration)
        return out

    def gradients(self, step: int, rows: list[GradientRow]) -> list[DiagnosticPayload]:
        out: list[DiagnosticPayload] = []
        with self._lock:
            for row in rows:
                if row.status != "measured":
                    for key in ("vanishing_gradient", "exploding_gradient"):
                        self._count[key, row.name] = 0
                    continue
                invalid = (row.nan or 0) + (row.inf or 0)
                if invalid:
                    e = self._emit(
                        step,
                        "nonfinite_gradient",
                        row.name,
                        severity="error",
                        observed=invalid,
                        expected="0 non-finite gradient elements",
                        explanation="The sampled optimizer step already has NaN or infinite gradient elements.",
                        confidence=1.0,
                        suggested_action="Inspect the loss and this layer's inputs; verify AMP unscale before clipping or the optimizer step.",
                        context={"nan": row.nan or 0, "inf": row.inf or 0, "numel": row.numel},
                    )
                    if e is not None:
                        out.append(e)
                    for key in ("vanishing_gradient", "exploding_gradient"):
                        self._count[key, row.name] = 0
                    continue
                if row.l2 is None or step < self.cfg.warmup_steps:
                    continue
                ratio = row.grad_weight_ratio
                for code, detected, expected, why, action, conf in [
                    (
                        "vanishing_gradient",
                        row.l2 < self.cfg.vanishing_l2,
                        f"L2 ≥ {self.cfg.vanishing_l2:g}",
                        "Several sampled gradients are close to zero; expected sparsity and gated units may explain this.",
                        "Check signal flow, saturation, initialization, and whether this layer should receive gradients.",
                        0.63,
                    ),
                    (
                        "exploding_gradient",
                        row.l2 > self.cfg.exploding_l2
                        or (ratio is not None and ratio > self.cfg.exploding_ratio),
                        f"L2 ≤ {self.cfg.exploding_l2:g}; gradient/weight L2 ≤ {self.cfg.exploding_ratio:g} when available",
                        "Several sampled gradients are large in absolute scale or relative to the weights.",
                        "Inspect input and loss scaling, learning rate, and whether gradient clipping is appropriate.",
                        0.73,
                    ),
                ]:
                    key = (code, row.name)
                    self._count[key] = self._count[key] + 1 if detected else 0
                    if self._count[key] >= self.cfg.consecutive:
                        e = self._emit(
                            step,
                            code,
                            row.name,
                            severity="warning",
                            observed=row.l2,
                            expected=expected,
                            explanation=why,
                            suggested_action=action,
                            confidence=conf,
                            context={
                                "grad_weight_ratio": ratio,
                                "numel": row.numel,
                                "observations": self._count[key],
                            },
                        )
                        if e is not None:
                            out.append(e)
        return out

    def hardware(self, step: int | None, sample: HardwareStatsPayload) -> list[DiagnosticPayload]:
        out: list[DiagnosticPayload] = []
        with self._lock:
            for gpu in sample.gpus:
                if gpu.memory_used_bytes is None or not gpu.memory_total_bytes:
                    continue
                fraction = gpu.memory_used_bytes / gpu.memory_total_bytes
                if fraction < self.cfg.vram_fraction:
                    continue
                e = self._emit(
                    step,
                    "high_vram",
                    f"GPU {gpu.index}",
                    severity="warning",
                    observed=fraction,
                    expected=f"Device VRAM use < {self.cfg.vram_fraction:.0%}",
                    explanation="Device-wide VRAM is nearly full; other processes can contribute.",
                    confidence=0.85,
                    suggested_action="Compare device use with this process's PyTorch reserved memory and reduce the batch if necessary.",
                    context={"used_bytes": gpu.memory_used_bytes, "total_bytes": gpu.memory_total_bytes},
                )
                if e is not None:
                    out.append(e)
        return out
