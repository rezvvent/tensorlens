"""Best-effort hardware measurements. Missing counters are represented by None."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import time
from typing import Any

import psutil

from ..events import CPUStats, DiskStats, GPUStats, HardwareStatsPayload, MemoryStats


def attempt(fn: Callable[..., Any], *args: Any) -> Any:
    try:
        return fn(*args)
    except Exception:
        return None


class HardwareMonitor:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.path = str(Path.cwd())
        self._fresh = True
        self._nvml: Any = None
        self._nvml_checked = False

    def _nv_devices(self) -> tuple[list[dict[str, Any]], dict[str, int]]:
        if not self._nvml_checked:
            self._nvml_checked = True
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml = pynvml
            except Exception:
                pass
        nv = self._nvml
        rows: list[dict[str, Any]] = []
        by_uuid: dict[str, int] = {}
        if nv is None:
            return rows, by_uuid
        for i in range(min(attempt(nv.nvmlDeviceGetCount) or 0, 32)):
            h = attempt(nv.nvmlDeviceGetHandleByIndex, i)
            if h is None:
                continue
            label = attempt(nv.nvmlDeviceGetName, h)
            uuid = attempt(nv.nvmlDeviceGetUUID, h)
            if isinstance(label, bytes):
                label = label.decode(errors="replace")
            if isinstance(uuid, bytes):
                uuid = uuid.decode(errors="replace")
            if uuid:
                by_uuid[str(uuid).lower().removeprefix("gpu-")] = len(rows)
            m = attempt(nv.nvmlDeviceGetMemoryInfo, h)
            u = attempt(nv.nvmlDeviceGetUtilizationRates, h)
            p = attempt(nv.nvmlDeviceGetPowerUsage, h)
            rows.append(
                dict(
                    index=i,
                    name=label,
                    utilization_percent=getattr(u, "gpu", None),
                    memory_used_bytes=getattr(m, "used", None),
                    memory_total_bytes=getattr(m, "total", None),
                    temperature_c=attempt(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
                    power_w=p / 1000 if p is not None else None,
                    graphics_clock_mhz=attempt(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_GRAPHICS),
                    memory_clock_mhz=attempt(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM),
                )
            )
        return rows, by_uuid

    def sample(self) -> HardwareStatsPayload:
        host = attempt(psutil.cpu_percent)
        pc = attempt(self.process.cpu_percent)
        mem = attempt(psutil.virtual_memory)
        disk = attempt(psutil.disk_usage, self.path)
        io = attempt(psutil.disk_io_counters)
        rss = attempt(self.process.memory_info)
        boot = attempt(psutil.boot_time)
        rows, mapping = self._nv_devices()
        try:
            import torch

            c = torch.cuda
            if c.is_initialized():
                for j in range(min(c.device_count(), 32)):
                    prop = attempt(c.get_device_properties, j)
                    uid = str(getattr(prop, "uuid", "") or "").lower().removeprefix("gpu-")
                    mapping_index = mapping.get(uid)
                    if mapping_index is None:
                        if len(rows) == 32:
                            break
                        rows.append(dict(index=32 + j, name=f"PyTorch CUDA {j} (logical)"))
                        mapping_index = len(rows) - 1
                    rows[mapping_index].update(
                        torch_allocated_bytes=attempt(c.memory_allocated, j),
                        torch_reserved_bytes=attempt(c.memory_reserved, j),
                        torch_peak_allocated_bytes=attempt(c.max_memory_allocated, j),
                    )
        except Exception:
            pass
        payload = HardwareStatsPayload(
            cpu=CPUStats(
                host_percent=None if self._fresh else host,
                process_percent=None if self._fresh else pc,
                threads=attempt(self.process.num_threads),
            ),
            memory=MemoryStats(
                host_total_bytes=getattr(mem, "total", None),
                host_available_bytes=getattr(mem, "available", None),
                host_percent=getattr(mem, "percent", None),
                rss_bytes=getattr(rss, "rss", None),
            ),
            disk=DiskStats(
                usage_percent=getattr(disk, "percent", None),
                read_bytes=getattr(io, "read_bytes", None),
                write_bytes=getattr(io, "write_bytes", None),
            ),
            uptime_seconds=max(0.0, time() - boot) if boot is not None else None,
            gpus=[GPUStats(**r) for r in rows],
        )
        self._fresh = False
        return payload

    def close(self) -> None:
        if self._nvml is not None:
            attempt(self._nvml.nvmlShutdown)
            self._nvml = None
