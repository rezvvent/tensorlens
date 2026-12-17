"""Nonblocking training-side ingestion and bounded background HTTP delivery."""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable
from threading import Event as Signal
from threading import Thread
from urllib.parse import urlsplit

from ..config import MonitorConfig
from ..events import Event, RunStarted
from .buffer import EventBuffer, QueueItem

PRIORITY = {
    "run_started": 6,
    "run_finished": 5,
    "run_status": 4,
    "diagnostic_event": 3,
    "scalar_metric": 2,
    "gradient_stats": 1,
    "hardware_stats": 0,
    "heartbeat": 0,
}
MAX_BODY = 1_800_000


class AsyncTransport:
    def __init__(
        self,
        config: MonitorConfig,
        on_tick: Callable[[], None] | None = None,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.buffer = EventBuffer(config.queue_capacity)
        self._on_tick = on_tick
        self._on_exit = on_exit
        self._stop = Signal()
        self._worker = Thread(target=self._serve, name="tensorlens-transport", daemon=True)
        self._url = urlsplit(config.endpoint.rstrip("/") + "/api/v1/events")
        self.last_error: str | None = None
        self._started: RunStarted | None = None
        self._confirmed_start = False

    def start(self) -> None:
        if self._worker.ident is None:
            self._worker.start()

    def submit(self, event: Event) -> bool:
        if self._stop.is_set():
            return False
        if isinstance(event, RunStarted):
            self._started = event
        return self.buffer.offer(QueueItem(event, PRIORITY[event.type]))

    def flush(self, timeout: float) -> bool:
        return self.buffer.drain(max(0.0, timeout)) and self.buffer.state()[1] == 0

    def close(self, timeout: float) -> bool:
        from time import monotonic

        end = monotonic() + timeout
        drained = self.flush(timeout)
        self._stop.set()
        if not drained:
            self.buffer.abandon_queued()
        if self._worker.ident is not None:
            self._worker.join(max(0.0, end - monotonic()))
        return drained

    @staticmethod
    def _encode(event: Event) -> bytes:
        return json.dumps(
            event.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()

    def _post(self, events: list[bytes]) -> bool:
        headers = {"Content-Type": "application/json", "User-Agent": "TensorLens/0.1"}
        if self.config.token:
            headers["Authorization"] = "Bearer " + self.config.token
        data = b'{"events":[' + b",".join(events) + b"]}"
        for n in range(self.config.max_attempts):
            if self._stop.is_set():
                return False
            cls = http.client.HTTPSConnection if self._url.scheme == "https" else http.client.HTTPConnection
            conn = cls(self._url.hostname, self._url.port, timeout=self.config.request_timeout)
            retry = True
            try:
                conn.request("POST", self._url.path, body=data, headers=headers)
                with conn.getresponse() as response:
                    if 200 <= response.status < 300:
                        self.last_error = None
                        return True
                    self.last_error = "HTTP " + str(response.status)
                    retry = response.status in (408, 425, 429) or response.status >= 500
            except (OSError, http.client.HTTPException):
                self.last_error = "ingest unavailable"
            finally:
                conn.close()
            if not retry or (n + 1 < self.config.max_attempts and self._stop.wait(min(0.6, 0.1 * (2**n)))):
                break
        return False

    def _deliver(self, items: list[QueueItem]) -> list[QueueItem]:
        failed: list[QueueItem] = []
        encoded: list[tuple[QueueItem, bytes]] = []
        for item in items:
            try:
                b = self._encode(item.event)
            except (ValueError, TypeError):
                failed.append(item)
                continue
            if len(b) + 32 > MAX_BODY:
                failed.append(item)
            else:
                encoded.append((item, b))
        i = 0
        while i < len(encoded):
            wire: list[bytes] = []
            paired: list[QueueItem] = []
            first = encoded[i][0].event
            if not self._confirmed_start and self._started is not None and not isinstance(first, RunStarted):
                wire.append(self._encode(self._started))
            size = 32 + sum(len(b) + 1 for b in wire)
            while i < len(encoded) and len(wire) < 128:
                item, b = encoded[i]
                if size + len(b) + 1 > MAX_BODY:
                    break
                wire.append(b)
                paired.append(item)
                i += 1
                size += len(b) + 1
            if not paired:
                failed.append(encoded[i][0])
                i += 1
            elif self._post(wire):
                self._confirmed_start = True
            else:
                failed.extend(paired)
        return failed

    def _serve(self) -> None:
        try:
            self._serve_loop()
        finally:
            if self._on_exit is not None:
                self._on_exit()

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            if self._on_tick is not None:
                try:
                    self._on_tick()
                except Exception:
                    pass
            items = self.buffer.take(self.config.batch_size, self.config.batch_interval)
            if not items:
                continue
            try:
                failed = self._deliver(items)
            except Exception:
                self.last_error = "transport encoding or delivery error"
                failed = items
            self.buffer.retire(items, failed)


__all__ = ["AsyncTransport", "EventBuffer"]
