"""TensorLens public SDK API. The schema can be used without importing torch."""

from typing import TYPE_CHECKING, Any

from .config import DiagnosticConfig, MonitorConfig

__version__ = "0.1.0"
__all__ = ["Monitor", "MonitorConfig", "DiagnosticConfig", "__version__"]

if TYPE_CHECKING:
    from .core.monitor import Monitor as Monitor


def __getattr__(name: str) -> Any:
    if name == "Monitor":
        from .core.monitor import Monitor

        return Monitor
    raise AttributeError(name)
