"""Internal collector registry. Third-party plugins are not exposed in Phase 1."""

from collections.abc import Callable
from typing import Any


class CollectorRegistry:
    def __init__(self) -> None:
        self._collectors: dict[str, Callable[..., Any]] = {}

    def add(self, name: str, collector: Callable[..., Any]) -> None:
        if name in self._collectors:
            raise KeyError(f"Collector already registered: {name}")
        self._collectors[name] = collector

    def get(self, name: str) -> Callable[..., Any]:
        return self._collectors[name]
