"""Explicit eager PyTorch observability without patching optimizer or model."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import isfinite
from numbers import Real
from time import monotonic
from types import TracebackType
from typing import Any, Literal

import torch

from ..collectors import CollectorRegistry
from ..collectors.gradients import capture
from ..collectors.hardware import HardwareMonitor
from ..config import MonitorConfig
from ..diagnostics import DiagnosticsEngine
from ..events import ScalarMetricPayload
from ..hooks import HookManager
from ..transport import AsyncTransport
from .run import RunManager, clean_metadata, safe_text

log = logging.getLogger("tensorlens")
RunPhase = Literal["idle", "running", "paused", "stopping", "completed", "failed"]
MAX_SAFE_INT = 9_007_199_254_740_991


def _step(v: Any) -> int:
    s = int(v)
    if s < 0 or s > MAX_SAFE_INT:
        raise ValueError("Invalid step")
    return s


def _scalar(v: Any) -> float | None:
    if isinstance(v, torch.Tensor):
        if v.numel() != 1 or v.is_complex():
            return None
        v = v.detach().item()
    if isinstance(v, Real) and not isinstance(v, bool):
        return float(v)
    return None


def _map(v: Any) -> dict[str, Any]:
    value = clean_metadata(v)
    return value if isinstance(value, dict) else {}


class Monitor:
    """Context manager around a training run. Call capture_gradients after backward."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        project: str = "default",
        run_name: str = "run",
        capture_every: int | None = None,
        endpoint: str | None = None,
        *,
        token: str | None = None,
        config: MonitorConfig | None = None,
        description: str = "",
        tags: Sequence[str] = (),
        hparams: Mapping[str, Any] | None = None,
    ) -> None:
        cfg = config if config is not None else MonitorConfig()
        changes: dict[str, Any] = {}
        if endpoint is not None:
            changes["endpoint"] = endpoint
        elif config is None and (value := os.environ.get("TENSORLENS_ENDPOINT")):
            changes["endpoint"] = value
        if capture_every is not None:
            changes["capture_every"] = capture_every
        if token is not None:
            changes["token"] = token
        elif cfg.token is None and (value := os.environ.get("TENSORLENS_TOKEN")):
            changes["token"] = value
        self.config = replace(cfg, **changes) if changes else cfg
        self.model, self.optimizer = model, optimizer
        self.project = safe_text(project, 160) or "default"
        self.run_name = safe_text(run_name, 160) or "run"
        self.description = safe_text(description, 1500)
        self.tags = [safe_text(t, 96) for t in tags[:32] if isinstance(t, str) and safe_text(t, 96)]
        self.hparams = _map(hparams)
        self.collectors = CollectorRegistry()
        self.collectors.add("gradients", capture)
        self.hooks = HookManager()
        self.hardware = HardwareMonitor() if self.config.collect_hardware else None
        if self.hardware is not None:
            self.collectors.add("hardware", self.hardware.sample)
        self.diagnostics = DiagnosticsEngine(self.config.detect)
        self._phase: RunPhase = "idle"
        self._last_step: int | None = None
        self._last_grad_step: int | None = None
        self._last_train_step: int | None = None
        self._last_train_at: float | None = None
        self._start_at = self._hardware_at = self._pulse_at = 0.0
        self.transport = AsyncTransport(
            self.config, self._tick, self.hardware.close if self.hardware else None
        )
        self._run = RunManager(self.transport)

    @property
    def run_id(self) -> str:
        return str(self._run.id)

    @property
    def status(self) -> RunPhase:
        return self._phase

    @property
    def dropped_events(self) -> int:
        return self.transport.buffer.state()[1]

    def _initial_data(self) -> dict[str, Any]:
        runtime = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "os": platform.system(),
            "machine": platform.machine(),
            "cuda_build": torch.version.cuda,
        }
        model: dict[str, Any] = {"class": type(self.model).__qualname__}
        hw: dict[str, Any] = {"logical_cpus": os.cpu_count()}
        try:
            n, train = 0, 0
            devices = set()
            for p in self.model.parameters():
                devices.add(str(p.device))
                try:
                    k = p.numel()
                except (ValueError, RuntimeError):
                    continue
                n += k
                train += k if p.requires_grad else 0
            model.update(parameters=n, trainable_parameters=train, devices=sorted(devices))
        except Exception:
            pass
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=0.20, check=False
            )
            sha = commit.stdout.strip()
            git = (
                {"commit": sha}
                if (
                    commit.returncode == 0
                    and 7 <= len(sha) <= 64
                    and all(x in "0123456789abcdef" for x in sha.lower())
                )
                else {}
            )
        except (OSError, subprocess.SubprocessError):
            git = {}
        return {
            "project": self.project,
            "name": self.run_name,
            "description": self.description,
            "tags": self.tags,
            "hparams": self.hparams,
            "model": _map(model),
            "runtime": _map(runtime),
            "hardware": _map(hw),
            "git": git,
        }

    def start(self) -> Monitor:
        with self._run.lock:
            if self._phase != "idle":
                return self
            self._start_at = monotonic()
            self._phase = "running"
            self._run.emit("run_started", self._initial_data())
            self.transport.start()
        return self

    def __enter__(self) -> Monitor:
        return self.start()

    def __exit__(
        self, typ: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.stop(status="failed" if typ else "completed", reason=typ.__name__ if typ else None)

    def pause(self) -> None:
        with self._run.lock:
            if self._phase == "running":
                self._phase = "paused"
                self._run.emit("run_status", {"status": "paused"}, self._last_step)

    def resume(self) -> None:
        with self._run.lock:
            if self._phase == "paused":
                self._phase = "running"
                self._last_train_at = None
                self._last_train_step = None
                self._run.emit("run_status", {"status": "running"}, self._last_step)

    def flush(self, timeout: float | None = None) -> bool:
        return self.transport.flush(self.config.shutdown_timeout if timeout is None else timeout)

    def stop(
        self,
        *,
        status: Literal["completed", "failed"] = "completed",
        reason: str | None = None,
        timeout: float | None = None,
    ) -> bool:
        with self._run.lock:
            if self._phase in ("idle", "stopping", "completed", "failed"):
                return self.dropped_events == 0
            self._phase = "stopping"
            self._run.emit(
                "run_finished",
                {
                    "status": status,
                    "reason": safe_text(reason, 240) if reason else None,
                    "dropped": self.dropped_events,
                },
                self._last_step,
            )
        self.hooks.clear()
        drained = self.transport.close(self.config.shutdown_timeout if timeout is None else max(0.0, timeout))
        with self._run.lock:
            self._phase = status
        return drained

    def close(self, timeout: float | None = None) -> bool:
        return self.stop(timeout=timeout)

    def _mark(self, step: int) -> None:
        self._last_step = step if self._last_step is None else max(step, self._last_step)

    def _tick(self) -> None:
        now = monotonic()
        sample = None
        if (
            self._phase in ("running", "paused")
            and self.hardware
            and now - self._hardware_at >= self.config.hardware_interval
        ):
            self._hardware_at = now
            sample = self.collectors.get("hardware")()
        with self._run.lock:
            if self._phase not in ("running", "paused"):
                return
            if sample is not None:
                self._run.emit("hardware_stats", sample, self._last_step)
                for d in self.diagnostics.hardware(self._last_step, sample):
                    self._run.emit("diagnostic_event", d, self._last_step)
            if now - self._pulse_at >= self.config.heartbeat_interval:
                self._pulse_at = now
                queued, dropped = self.transport.buffer.state()
                self._run.emit(
                    "heartbeat",
                    {"status": self._phase, "queue_size": queued, "dropped": dropped},
                    self._last_step,
                )

    def capture_gradients(self, *, step: int) -> None:
        """Observe gradients for a sampled optimizer step without editing buffers."""
        if self._phase != "running":
            return
        try:
            s = _step(step)
            with self._run.lock:
                self._mark(s)
                if (
                    self._last_grad_step is not None and s <= self._last_grad_step
                ) or s % self.config.capture_every:
                    return
                self._last_grad_step = s
            layers = self.collectors.get("gradients")(self.model, self.config)
            with self._run.lock:
                if self._phase != "running":
                    return
                for n in range(0, len(layers), 64):
                    self._run.emit("gradient_stats", {"layers": layers[n : n + 64]}, s)
                for d in self.diagnostics.gradients(s, layers):
                    self._run.emit("diagnostic_event", d, s)
        except Exception:
            log.debug("Gradient collection skipped", exc_info=False)

    def log(
        self,
        *,
        step: int,
        loss: Any = None,
        learning_rate: Any = None,
        accuracy: Any = None,
        batch_size: int | None = None,
        epoch: float | None = None,
        split: str = "train",
        samples: int | None = None,
        tokens: int | None = None,
        total_steps: int | None = None,
        step_time_ms: float | None = None,
        custom_metrics: Mapping[str, Any] | None = None,
        **metrics: Any,
    ) -> None:
        if self._phase != "running":
            return
        try:
            s = _step(step)
            mode = (
                "validation"
                if split in ("val", "eval", "validation")
                else "train"
                if split == "train"
                else "other"
            )
            now = monotonic()
            elapsed = max(0.0, now - self._start_at)
            elapsed_ms = _scalar(step_time_ms)
            if elapsed_ms is not None and not (isfinite(elapsed_ms) and elapsed_ms > 0):
                elapsed_ms = None
            if (
                mode == "train"
                and elapsed_ms is None
                and self._last_train_at is not None
                and self._last_train_step is not None
            ):
                elapsed_ms = 1000 * (now - self._last_train_at) / max(1, s - self._last_train_step)
            if mode == "train":
                self._last_train_at, self._last_train_step = now, s
            if (
                learning_rate is None
                and mode == "train"
                and self.optimizer is not None
                and self.optimizer.param_groups
            ):
                learning_rate = self.optimizer.param_groups[0].get("lr")
            quantities: dict[str, Any] = dict(custom_metrics or {})
            quantities.update(metrics)
            if loss is not None:
                quantities["loss"] = loss
            if accuracy is not None:
                quantities["accuracy"] = accuracy
            if learning_rate is not None:
                quantities["learning_rate"] = learning_rate
            quantities["elapsed_seconds"] = elapsed
            units = {"elapsed_seconds": "s"}
            if elapsed_ms and elapsed_ms > 0:
                quantities["step_time_ms"] = elapsed_ms
                units["step_time_ms"] = "ms"
                samples = samples if samples is not None else batch_size
                if samples is not None and samples >= 0:
                    quantities["samples_per_second"] = samples * 1000 / elapsed_ms
                    units["samples_per_second"] = "samples/s"
                if tokens is not None and tokens >= 0:
                    quantities["tokens_per_second"] = tokens * 1000 / elapsed_ms
                    units["tokens_per_second"] = "tokens/s"
                if total_steps is not None and total_steps >= s:
                    quantities["eta_seconds"] = max(0, total_steps - s - 1) * elapsed_ms / 1000
                    units["eta_seconds"] = "s"
            collected: dict[str, float | None] = {}
            nonfinite: list[str] = []
            for name in list(
                dict.fromkeys(
                    [
                        k
                        for k in (
                            "loss",
                            "accuracy",
                            "learning_rate",
                            "step_time_ms",
                            "elapsed_seconds",
                            "samples_per_second",
                            "tokens_per_second",
                            "eta_seconds",
                        )
                        if k in quantities
                    ]
                    + list(quantities)
                )
            )[:112]:
                if not isinstance(name, str) or not (key := safe_text(name, 96)):
                    continue
                try:
                    v = _scalar(quantities[name])
                except Exception:
                    continue
                if v is not None:
                    collected[key] = v if isfinite(v) else None
                    if not isfinite(v):
                        nonfinite.append(key)
            e = _scalar(epoch)
            if e is not None and (not isfinite(e) or e < 0):
                e = None
            size = int(batch_size) if batch_size is not None and batch_size >= 0 else None
            with self._run.lock:
                if self._phase != "running":
                    return
                self._mark(s)
                if collected and (s % self.config.scalar_every == 0 or nonfinite):
                    self._run.emit(
                        "scalar_metric",
                        ScalarMetricPayload(
                            metrics=collected,
                            nonfinite=nonfinite,
                            split=mode,
                            epoch=e,
                            batch_size=size,
                            units=units,
                        ),
                        s,
                    )
                for d in self.diagnostics.scalars(s, nonfinite, elapsed_ms, mode):
                    self._run.emit("diagnostic_event", d, s)
        except Exception:
            log.debug("Scalar collection skipped", exc_info=False)
