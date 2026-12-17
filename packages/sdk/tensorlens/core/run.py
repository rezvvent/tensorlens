from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timezone
from math import isfinite
from threading import RLock
from typing import Any
from uuid import UUID, uuid4

from pydantic import JsonValue

from ..events import event_adapter
from ..transport import AsyncTransport

_SENSITIVE = re.compile(
    r"password|secret|credential|bearer|private[._ -]?key|api[._ -]?key|token|authorization", re.I
)
_TOKEN_TEXT = re.compile(
    r"(?i)(?:\bbearer\s+|\b(?:password|token|secret|api[_-]?key)\s*[:=]\s*)[^\s,;]+|"
    r"\b(?:sk|ghp|gho|hf|xoxb)[-_][A-Za-z0-9_-]{10,}|(?:https?://)[^ /:@]+:[^ /@]+@"
)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def safe_text(v: str, length: int) -> str:
    return _TOKEN_TEXT.sub("[redacted]", _CONTROL.sub(" ", v)).strip()[:length]


def clean_metadata(value: Any, depth: int = 0) -> JsonValue:
    if depth > 3:
        return None
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for k, v in list(value.items())[:32]:
            if isinstance(k, str) and (name := safe_text(k, 90)):
                result[name] = "[redacted]" if _SENSITIVE.search(k) else clean_metadata(v, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [clean_metadata(i, depth + 1) for i in value[:16]]
    if isinstance(value, str):
        return safe_text(value, 200)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return min(max(value, -9_007_199_254_740_991), 9_007_199_254_740_991)
    if isinstance(value, float):
        return value if isfinite(value) else None
    return None


class RunManager:
    def __init__(self, transport: AsyncTransport) -> None:
        self.id: UUID = uuid4()
        self.transport = transport
        self.sequence = 0
        self.lock = RLock()

    def emit(self, typ: str, payload: Any, step: int | None = None) -> bool:
        with self.lock:
            seq = self.sequence + 1
            e = event_adapter.validate_python(
                {
                    "event_id": uuid4(),
                    "schema_version": 1,
                    "run_id": self.id,
                    "sequence": seq,
                    "timestamp": datetime.now(timezone.utc),
                    "step": step,
                    "type": typ,
                    "payload": payload,
                }
            )
            self.sequence = seq
            return self.transport.submit(e)
