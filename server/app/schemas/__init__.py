from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal[
    "run_started",
    "run_finished",
    "run_status",
    "scalar_metric",
    "gradient_stats",
    "hardware_stats",
    "diagnostic_event",
    "heartbeat",
]


class Subscribe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["subscribe"]
    after_seq: int = Field(default=0, ge=0, le=2**63 - 1)
    token: str | None = Field(default=None, max_length=1024)
