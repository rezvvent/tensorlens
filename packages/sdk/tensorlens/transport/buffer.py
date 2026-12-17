from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from threading import Condition
from time import monotonic

from ..events import Event


@dataclass(frozen=True, slots=True)
class QueueItem:
    event: Event
    priority: int


class EventBuffer:
    """Bounded, priority-aware FIFO. Eviction never reorders surviving sequences."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._queue: deque[QueueItem] = deque()
        self._cv = Condition()
        self._active = 0
        self._dropped: Counter[str] = Counter()

    def offer(self, item: QueueItem) -> bool:
        with self._cv:
            if len(self._queue) >= self.capacity:
                i = min(range(len(self._queue)), key=lambda n: self._queue[n].priority)
                old = self._queue[i]
                if old.priority > item.priority:
                    self._dropped[item.event.type] += 1
                    return False
                del self._queue[i]
                self._dropped[old.event.type] += 1
            self._queue.append(item)
            self._cv.notify_all()
            return True

    def take(self, limit: int, wait: float) -> list[QueueItem]:
        with self._cv:
            deadline = monotonic() + wait
            while len(self._queue) < limit and (remaining := deadline - monotonic()) > 0:
                self._cv.wait(remaining)
            items = [self._queue.popleft() for _ in range(min(limit, len(self._queue)))]
            self._active += len(items)
            return items

    def retire(self, items: list[QueueItem], failed: list[QueueItem]) -> None:
        with self._cv:
            self._active -= len(items)
            self._dropped.update(i.event.type for i in failed)
            self._cv.notify_all()

    def drain(self, timeout: float) -> bool:
        with self._cv:
            end = monotonic() + timeout
            while self._queue or self._active:
                remaining = end - monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(remaining)
            return True

    def abandon_queued(self) -> None:
        with self._cv:
            self._dropped.update(i.event.type for i in self._queue)
            self._queue.clear()
            self._cv.notify_all()

    def state(self) -> tuple[int, int]:
        with self._cv:
            return len(self._queue) + self._active, self._dropped.total()

    @property
    def dropped_by_type(self) -> dict[str, int]:
        with self._cv:
            return dict(self._dropped)
