import math
import re
from datetime import datetime, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import bindparam, event, func, or_, select, text, tuple_
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import create_async_engine

from ..models import events, runs


class StoreError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def utc():
    return datetime.now(timezone.utc).isoformat()


def redact(value):
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if re.search(
                    r"token|password|secret|credential|api[_-]?key|authorization|private[_-]?key", key, re.I
                )
                else redact(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Storage:
    def __init__(self, path, disconnected_seconds=60):
        self.path = Path(path).expanduser().resolve()
        self.disconnected_seconds = disconnected_seconds
        self.engine = create_async_engine(
            URL.create("sqlite+aiosqlite", database=str(self.path)), connect_args={"timeout": 10}
        )

        @event.listens_for(self.engine.sync_engine, "connect")
        def configure(dbapi_connection, _):
            cur = dbapi_connection.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=10000")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

    async def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        async with self.engine.begin() as conn:
            await conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            await conn.exec_driver_sql("BEGIN IMMEDIATE")

            def upgrade(sync_conn):
                cfg = Config()
                cfg.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
                cfg.attributes["connection"] = sync_conn
                command.upgrade(cfg, "head")

            await conn.run_sync(upgrade)

    async def close(self):
        await self.engine.dispose()

    async def health(self):
        async with self.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def ingest(self, envelopes):
        ordered = sorted(envelopes, key=lambda e: (e["run_id"], e["sequence"]))
        duplicates = 0
        changes = []
        async with self.engine.begin() as con:
            await con.exec_driver_sql("BEGIN IMMEDIATE")
            ids = {e["event_id"] for e in ordered}
            pairs = {(e["run_id"], e["sequence"]) for e in ordered}
            run_ids = {pair[0] for pair in pairs}
            saved = (
                (
                    await con.execute(
                        select(events.c.envelope).where(
                            or_(
                                events.c.event_id.in_(ids),
                                tuple_(events.c.run_id, events.c.sequence).in_(pairs),
                            )
                        )
                    )
                )
                .scalars()
                .all()
            )
            by_id = {e["event_id"]: e for e in saved}
            by_seq = {(e["run_id"], e["sequence"]): e for e in saved}
            records = (await con.execute(select(runs).where(runs.c.id.in_(run_ids)))).mappings().all()
            run_cache = {r["id"]: dict(r) for r in records}
            new_runs = set()
            dirty = set()
            now = utc()
            for raw in ordered:
                e = (
                    {**raw, "payload": redact(raw["payload"])}
                    if raw["type"] in ("run_started", "diagnostic_event")
                    else raw
                )
                rid, seq, kind, payload = e["run_id"], e["sequence"], e["type"], e["payload"]
                existing = by_id.get(e["event_id"])
                occupied = by_seq.get((rid, seq))
                if existing is not None or occupied is not None:
                    if existing == occupied == e:
                        duplicates += 1
                        continue
                    raise StoreError(409, "event_conflict", "Event ID or sequence already used")
                run = run_cache.get(rid)
                if kind == "run_started":
                    if run is not None or seq != 1:
                        raise StoreError(409, "run_conflict", "run_started must be the first event")
                    meta = {
                        key: payload.get(key, [] if key == "tags" else "" if key == "description" else {})
                        for key in ("description", "tags", "hparams", "model", "runtime", "hardware", "git")
                    }
                    run_cache[rid] = dict(
                        id=rid,
                        project=payload["project"],
                        name=payload["name"],
                        meta=meta,
                        status="running",
                        started_at=e["timestamp"],
                        updated_at=now,
                        finished_at=None,
                        last_sequence=seq,
                        dropped=0,
                    )
                    new_runs.add(rid)
                elif run is None:
                    raise StoreError(409, "unknown_run", "Send run_started before run telemetry")
                elif seq <= run["last_sequence"]:
                    raise StoreError(409, "out_of_order", "Sequence must increase within the run")
                else:
                    run.update(updated_at=now, last_sequence=seq)
                    if run["status"] not in ("completed", "failed"):
                        if kind in ("run_status", "run_finished"):
                            run["status"] = payload["status"]
                        if kind == "run_finished":
                            run["finished_at"] = e["timestamp"]
                    if kind in ("run_finished", "heartbeat"):
                        run["dropped"] = max(run["dropped"], payload.get("dropped", 0))
                    dirty.add(rid)
                by_id[e["event_id"]] = by_seq[rid, seq] = e
                changes.append(
                    dict(
                        event_id=e["event_id"],
                        run_id=rid,
                        sequence=seq,
                        type=kind,
                        step=e.get("step"),
                        envelope=e,
                    )
                )
            if new_runs:
                await con.execute(runs.insert(), [run_cache[rid] for rid in new_runs])
            if dirty - new_runs:
                fields = ("updated_at", "last_sequence", "status", "finished_at", "dropped")
                await con.execute(
                    runs.update().where(runs.c.id == bindparam("run_key")),
                    [
                        {"run_key": rid, **{key: run_cache[rid][key] for key in fields}}
                        for rid in dirty - new_runs
                    ],
                )
            if changes:
                await con.execute(events.insert(), changes)
        return {"accepted": len(changes), "duplicates": duplicates}

    def view(self, row):
        d = dict(row)
        d.update(d.pop("meta"))
        if (
            d["status"] in ("running", "paused")
            and (datetime.now(timezone.utc) - datetime.fromisoformat(d["updated_at"])).total_seconds()
            > self.disconnected_seconds
        ):
            d["status"] = "disconnected"
        return d

    async def get_run(self, rid):
        async with self.engine.connect() as con:
            row = (await con.execute(select(runs).where(runs.c.id == rid))).mappings().one_or_none()
            if row is None:
                raise StoreError(404, "run_not_found", "Run not found")
            return self.view(row)

    async def list_runs(self, *, project=None, limit=100, offset=0):
        q = select(runs).order_by(runs.c.updated_at.desc(), runs.c.id).limit(limit + 1).offset(offset)
        if project is not None:
            q = q.where(runs.c.project == project)
        async with self.engine.connect() as con:
            rows = (await con.execute(q)).mappings().all()
            return {
                "items": [self.view(row) for row in rows[:limit]],
                "next_offset": offset + limit if len(rows) > limit else None,
            }

    async def projects(self, limit, offset):
        q = (
            select(
                runs.c.project.label("name"),
                func.count().label("run_count"),
                func.max(runs.c.updated_at).label("updated_at"),
            )
            .group_by(runs.c.project)
            .order_by(runs.c.project)
            .limit(limit + 1)
            .offset(offset)
        )
        async with self.engine.connect() as con:
            rows = (await con.execute(q)).mappings().all()
            return {
                "items": [dict(row) for row in rows[:limit]],
                "next_offset": offset + limit if len(rows) > limit else None,
            }

    async def page(
        self, rid, after_seq, limit, *, kind=None, start=None, end=None, stride=1, metric=None, split=None
    ):
        q = select(events.c.envelope).where(events.c.run_id == rid, events.c.sequence > after_seq)
        if kind is not None:
            q = q.where(events.c.type == kind)
        if start is not None:
            q = q.where(events.c.step >= start)
        if end is not None:
            q = q.where(events.c.step <= end)
        if stride > 1:
            q = q.where(events.c.step % stride == 0)
        if split:
            q = q.where(func.json_extract(events.c.envelope, "$.payload.split") == split)
        if metric is not None:
            q = q.where(
                select(1)
                .select_from(
                    func.json_each(events.c.envelope, "$.payload.metrics")
                    .table_valued("key", "value")
                    .alias("kv")
                )
                .where(text("kv.key = :metric"))
                .correlate(events)
                .exists()
            ).params(metric=metric)
        async with self.engine.connect() as con:
            all_rows = (await con.execute(q.order_by(events.c.sequence).limit(limit + 1))).scalars().all()
        data = all_rows[:limit]
        return {
            "items": data,
            "next_after_seq": data[-1]["sequence"] if data else after_seq,
            "has_more": len(all_rows) > limit,
        }
