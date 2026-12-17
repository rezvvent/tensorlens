"""Small, JSON-only shared SDK/server event contract (no PyTorch imports)."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, TypeAdapter

SchemaVersion = Literal[1]
ShortText = Annotated[str, Field(min_length=1, max_length=160)]
Step = Annotated[int, Field(ge=0, le=9_007_199_254_740_991)]
Count = Annotated[int, Field(ge=0)]
Sequence = Annotated[int, Field(ge=1, le=9_007_199_254_740_991)]
MetricKey = Annotated[str, Field(min_length=1, max_length=96)]
Tags = Annotated[list[ShortText], Field(max_length=32)]
Metadata = Annotated[dict[ShortText, JsonValue], Field(max_length=64)]


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class RunStartedPayload(WireModel):
    project: ShortText
    name: ShortText
    description: str = Field(default="", max_length=1500)
    tags: Tags = Field(default_factory=list)
    hparams: Metadata = Field(default_factory=dict)
    model: Metadata = Field(default_factory=dict)
    runtime: Metadata = Field(default_factory=dict)
    hardware: Metadata = Field(default_factory=dict)
    git: Metadata = Field(default_factory=dict)


class RunStatusPayload(WireModel):
    status: Literal["running", "paused"]
    reason: str | None = Field(default=None, max_length=240)


class RunFinishedPayload(WireModel):
    status: Literal["completed", "failed"]
    reason: str | None = Field(default=None, max_length=240)
    dropped: Count = 0


class ScalarMetricPayload(WireModel):
    metrics: dict[MetricKey, FiniteFloat | None] = Field(min_length=1, max_length=112)
    nonfinite: list[MetricKey] = Field(default_factory=list, max_length=112)
    split: Literal["train", "validation", "other"] = "train"
    epoch: FiniteFloat | None = Field(default=None, ge=0)
    batch_size: Count | None = None
    units: dict[MetricKey, ShortText] = Field(default_factory=dict, max_length=32)


class Histogram(WireModel):
    edges: list[FiniteFloat] = Field(min_length=2, max_length=101)
    counts: list[Count] = Field(min_length=1, max_length=100)
    underflow: Count
    overflow: Count
    sampled: Count


class GradientRow(WireModel):
    name: str = Field(min_length=1, max_length=512)
    shape: list[Count] = Field(default_factory=list, max_length=32)
    dtype: ShortText | None = None
    device: ShortText | None = None
    status: Literal["measured", "missing", "frozen", "empty", "unsupported"]
    numel: Count
    finite: Count | None = None
    zeros: Count | None = None
    nan: Count | None = None
    inf: Count | None = None
    l1: FiniteFloat | None = None
    l2: FiniteFloat | None = None
    max_abs: FiniteFloat | None = None
    mean: FiniteFloat | None = None
    std: FiniteFloat | None = None
    min: FiniteFloat | None = None
    max: FiniteFloat | None = None
    weight_l2: FiniteFloat | None = None
    grad_weight_ratio: FiniteFloat | None = None
    histogram: Histogram | None = None


class GradientStatsPayload(WireModel):
    layers: list[GradientRow] = Field(min_length=1, max_length=128)


class CPUStats(WireModel):
    host_percent: FiniteFloat | None = None
    process_percent: FiniteFloat | None = None
    threads: Count | None = None


class MemoryStats(WireModel):
    host_total_bytes: Count | None = None
    host_available_bytes: Count | None = None
    host_percent: FiniteFloat | None = None
    rss_bytes: Count | None = None


class DiskStats(WireModel):
    usage_percent: FiniteFloat | None = None
    read_bytes: Count | None = None
    write_bytes: Count | None = None


class GPUStats(WireModel):
    index: Count
    name: ShortText | None = None
    utilization_percent: FiniteFloat | None = None
    memory_used_bytes: Count | None = None
    memory_total_bytes: Count | None = None
    temperature_c: FiniteFloat | None = None
    power_w: FiniteFloat | None = None
    graphics_clock_mhz: Count | None = None
    memory_clock_mhz: Count | None = None
    torch_allocated_bytes: Count | None = None
    torch_reserved_bytes: Count | None = None
    torch_peak_allocated_bytes: Count | None = None


class HardwareStatsPayload(WireModel):
    cpu: CPUStats = Field(default_factory=CPUStats)
    memory: MemoryStats = Field(default_factory=MemoryStats)
    disk: DiskStats = Field(default_factory=DiskStats)
    uptime_seconds: FiniteFloat | None = None
    gpus: list[GPUStats] = Field(default_factory=list, max_length=32)


class DiagnosticPayload(WireModel):
    code: ShortText
    severity: Literal["info", "warning", "error"]
    layer: str | None = Field(default=None, max_length=512)
    observed: FiniteFloat | None = None
    expected: str = Field(min_length=1, max_length=320)
    explanation: str = Field(min_length=1, max_length=600)
    confidence: FiniteFloat = Field(ge=0, le=1)
    suggested_action: str = Field(min_length=1, max_length=600)
    context: Metadata = Field(default_factory=dict)


class HeartbeatPayload(WireModel):
    status: Literal["running", "paused"]
    queue_size: Count
    dropped: Count


class BaseEvent(WireModel):
    event_id: UUID
    schema_version: SchemaVersion = 1
    run_id: UUID
    sequence: Sequence
    timestamp: AwareDatetime
    step: Step | None = None


class RunStarted(BaseEvent):
    type: Literal["run_started"] = "run_started"
    payload: RunStartedPayload


class RunStatus(BaseEvent):
    type: Literal["run_status"] = "run_status"
    payload: RunStatusPayload


class RunFinished(BaseEvent):
    type: Literal["run_finished"] = "run_finished"
    payload: RunFinishedPayload


class ScalarMetric(BaseEvent):
    type: Literal["scalar_metric"] = "scalar_metric"
    payload: ScalarMetricPayload


class GradientStats(BaseEvent):
    type: Literal["gradient_stats"] = "gradient_stats"
    payload: GradientStatsPayload


class HardwareStats(BaseEvent):
    type: Literal["hardware_stats"] = "hardware_stats"
    payload: HardwareStatsPayload


class DiagnosticEvent(BaseEvent):
    type: Literal["diagnostic_event"] = "diagnostic_event"
    payload: DiagnosticPayload


class Heartbeat(BaseEvent):
    type: Literal["heartbeat"] = "heartbeat"
    payload: HeartbeatPayload


Event = Annotated[
    RunStarted
    | RunStatus
    | RunFinished
    | ScalarMetric
    | GradientStats
    | HardwareStats
    | DiagnosticEvent
    | Heartbeat,
    Field(discriminator="type"),
]
event_adapter: TypeAdapter[Event] = TypeAdapter(Event)


class EventBatch(WireModel):
    events: list[Event] = Field(min_length=1, max_length=128)
