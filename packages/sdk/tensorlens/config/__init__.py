from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class DiagnosticConfig:
    warmup_steps: int = 20
    cooldown_steps: int = 40
    consecutive: int = 2
    vanishing_l2: float = 1e-7
    exploding_l2: float = 1e3
    exploding_ratio: float = 10.0
    slowdown_factor: float = 3.0
    vram_fraction: float = 0.95

    def __post_init__(self) -> None:
        if self.warmup_steps < 0 or self.cooldown_steps < 0 or self.consecutive < 1:
            raise ValueError("Invalid diagnostics window")
        numeric = (self.vanishing_l2, self.exploding_l2, self.exploding_ratio, self.slowdown_factor)
        if any(not isfinite(x) or x <= 0 for x in numeric) or not 0 < self.vram_fraction <= 1:
            raise ValueError("Invalid diagnostics thresholds")


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    endpoint: str = "http://127.0.0.1:8765"
    token: str | None = field(default=None, repr=False)
    capture_every: int = 10
    scalar_every: int = 1
    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    max_layers: int = 128
    histogram_samples: int = 2048
    queue_capacity: int = 256
    batch_size: int = 24
    batch_interval: float = 0.16
    request_timeout: float = 0.7
    max_attempts: int = 3
    shutdown_timeout: float = 3.0
    hardware_interval: float = 3.0
    heartbeat_interval: float = 3.0
    collect_hardware: bool = True
    detect: DiagnosticConfig = field(default_factory=DiagnosticConfig)

    def __post_init__(self) -> None:
        u = urlsplit(self.endpoint)
        if (
            u.scheme not in ("http", "https")
            or not u.hostname
            or u.username
            or u.password
            or u.query
            or u.fragment
        ):
            raise ValueError("endpoint must be an HTTP(S) URL without credentials, query, or fragment")
        if u.scheme == "http" and u.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("remote endpoints must use HTTPS")
        u.port  # validates malformed ports
        if self.token and ("\n" in self.token or "\r" in self.token):
            raise ValueError("Invalid token")
        if not 1 <= self.capture_every or not 1 <= self.scalar_every:
            raise ValueError("sample intervals must be positive")
        if not 1 <= self.max_layers <= 512 or not 0 <= self.histogram_samples <= 8192:
            raise ValueError("Invalid gradient collection limits")
        if not 3 <= self.queue_capacity <= 16384 or not 1 <= self.batch_size <= 128:
            raise ValueError("Invalid transport queue or batch size")
        positive = (
            self.batch_interval,
            self.request_timeout,
            self.shutdown_timeout,
            self.hardware_interval,
            self.heartbeat_interval,
        )
        if any(not isfinite(x) or x <= 0 for x in positive) or not 1 <= self.max_attempts <= 12:
            raise ValueError("Invalid transport or sampling timings")
