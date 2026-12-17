from sqlalchemy import JSON, Column, ForeignKey, Index, Integer, MetaData, String, Table, UniqueConstraint

metadata = MetaData()
runs = Table(
    "runs",
    metadata,
    Column("id", String, primary_key=True),
    Column("project", String, nullable=False),
    Column("name", String, nullable=False),
    Column("meta", JSON, nullable=False),
    Column("status", String, nullable=False),
    Column("started_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("finished_at", String),
    Column("last_sequence", Integer, nullable=False),
    Column("dropped", Integer, nullable=False),
)
Index("ix_runs_project_updated", runs.c.project, runs.c.updated_at)
events = Table(
    "events",
    metadata,
    Column("event_id", String, primary_key=True),
    Column("run_id", String, ForeignKey("runs.id"), nullable=False),
    Column("sequence", Integer, nullable=False),
    Column("type", String, nullable=False),
    Column("step", Integer),
    Column("envelope", JSON, nullable=False),
    UniqueConstraint("run_id", "sequence", name="uq_events_run_sequence"),
)
Index("ix_events_run_type_sequence", events.c.run_id, events.c.type, events.c.sequence)
Index("ix_events_run_step", events.c.run_id, events.c.step)
