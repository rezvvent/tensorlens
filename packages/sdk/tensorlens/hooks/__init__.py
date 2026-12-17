"""Owned hook handles; Phase 1 attaches no model/backward hooks by default."""

from __future__ import annotations

from threading import RLock
from typing import Protocol


class HookHandle(Protocol):
    def remove(self) -> None: ...


class HookManager:
    def __init__(self) -> None:
        self._handles: list[HookHandle] = []
        self._lock = RLock()

    def add(self, handle: HookHandle) -> HookHandle:
        with self._lock:
            self._handles.append(handle)
        return handle

    def clear(self) -> None:
        with self._lock:
            members, self._handles = self._handles, []
        for handle in reversed(members):
            try:
                handle.remove()
            except Exception:
                continue
