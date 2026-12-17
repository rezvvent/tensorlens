from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request
from pydantic import ValidationError
from tensorlens.events import EventBatch

from ..schemas import Kind
from ..services import authorized, origin_ok
from ..storage import StoreError

router = APIRouter(prefix="/api/v1")
MAX_BODY = 2 * 1024 * 1024
Seq = Annotated[int, Query(ge=0, le=2**63 - 1)]
PageSize = Annotated[int, Query(ge=1, le=500)]


async def require(request: Request, authorization: Annotated[str | None, Header()] = None):
    token = authorization[7:] if authorization and authorization.lower().startswith("bearer ") else ""
    if not authorized(request.app.state.settings, token):
        raise StoreError(401, "unauthorized", "Valid bearer token required")
    if not origin_ok(request.app.state.settings, request.headers.get("origin"), request.url):
        raise StoreError(403, "invalid_origin", "Origin not allowed")
    return request.app.state.storage


@router.get("/health")
async def health(db=Depends(require)):
    await db.health()
    return {"status": "ok", "schema_version": 1}


@router.get("/schema/events")
async def event_schema(_db=Depends(require)):
    return EventBatch.model_json_schema()


@router.post("/events")
async def push(request: Request, db=Depends(require)):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise StoreError(415, "invalid_content_type", "Send application/json")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_BODY:
            raise StoreError(413, "body_too_large", "Request body exceeds 2 MiB")
        raw.extend(chunk)
    try:
        batch = EventBatch.model_validate_json(bytes(raw))
        if not 1 <= len(batch.events) <= 128:
            raise StoreError(422, "invalid_batch", "Expected 1 to 128 events")
        items = [event.model_dump(mode="json") for event in batch.events]
    except ValidationError as err:
        first = err.errors(include_input=False, include_context=False, include_url=False)[0]
        field = ".".join(str(k) for k in first["loc"][:6])[:150]
        raise StoreError(
            422, "invalid_batch", f"Invalid event at {field or 'body'} ({first['type']})"
        ) from None
    return await db.ingest(items)


@router.get("/projects")
async def projects(limit: PageSize = 100, offset: Seq = 0, db=Depends(require)):
    return await db.projects(limit, offset)


@router.get("/runs")
async def runs(
    project: Annotated[str | None, Query(max_length=180)] = None,
    limit: PageSize = 100,
    offset: Seq = 0,
    db=Depends(require),
):
    return await db.list_runs(project=project, limit=limit, offset=offset)


@router.get("/runs/{rid}")
async def run(rid: UUID, db=Depends(require)):
    return await db.get_run(str(rid))


async def list_events(
    db, rid, after_seq, limit, type, step_start, step_end, stride=1, metric=None, split=None
):
    if step_start is not None and step_end is not None and step_start > step_end:
        raise StoreError(422, "invalid_step_filter", "Step range must be increasing")
    await db.get_run(str(rid))
    return await db.page(
        str(rid),
        after_seq,
        limit,
        kind=type,
        start=step_start,
        end=step_end,
        stride=stride,
        metric=metric,
        split=split,
    )


@router.get("/runs/{rid}/events")
async def events(
    rid: UUID,
    after_seq: Seq = 0,
    limit: PageSize = 100,
    type: Kind | None = None,
    step_start: Annotated[int | None, Query(ge=0, le=2**63 - 1)] = None,
    step_end: Annotated[int | None, Query(ge=0, le=2**63 - 1)] = None,
    db=Depends(require),
):
    return await list_events(db, rid, after_seq, limit, type, step_start, step_end)


@router.get("/runs/{rid}/metrics")
async def metrics(
    rid: UUID,
    after_seq: Seq = 0,
    limit: PageSize = 100,
    step_start: Annotated[int | None, Query(ge=0, le=2**63 - 1)] = None,
    step_end: Annotated[int | None, Query(ge=0, le=2**63 - 1)] = None,
    stride: Annotated[int, Query(ge=1, le=100000)] = 1,
    name: Annotated[str | None, Query(max_length=160)] = None,
    split: Literal["train", "validation", "other"] | None = None,
    db=Depends(require),
):
    return await list_events(
        db, rid, after_seq, limit, "scalar_metric", step_start, step_end, stride, name, split
    )


def typed_route(kind):
    async def endpoint(
        rid: UUID,
        after_seq: Seq = 0,
        limit: PageSize = 100,
        step_start: Annotated[int | None, Query(ge=0, le=2**63 - 1)] = None,
        step_end: Annotated[int | None, Query(ge=0, le=2**63 - 1)] = None,
        db=Depends(require),
    ):
        return await list_events(db, rid, after_seq, limit, kind, step_start, step_end)

    return endpoint


for path, kind in (
    ("layers", "gradient_stats"),
    ("diagnostics", "diagnostic_event"),
    ("hardware", "hardware_stats"),
):
    router.add_api_route(f"/runs/{{rid}}/{path}", typed_route(kind), methods=["GET"], name=path)
