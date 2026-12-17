import asyncio
from time import monotonic
from uuid import UUID

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from ..schemas import Subscribe
from ..services import authorized, origin_ok
from ..storage import StoreError

router = APIRouter(prefix="/api/v1")


@router.websocket("/ws/runs/{rid}")
async def run_stream(ws: WebSocket, rid: str):
    settings, db = ws.app.state.settings, ws.app.state.storage
    if not origin_ok(settings, ws.headers.get("origin"), ws.url):
        await ws.close(code=1008)
        return
    await ws.accept()
    reader = None
    try:
        try:
            run_id = str(UUID(rid))
            raw = await asyncio.wait_for(ws.receive_text(), 5)
            if len(raw) > 4096:
                await ws.close(code=1009)
                return
            sub = Subscribe.model_validate_json(raw)
        except (ValueError, ValidationError, asyncio.TimeoutError, KeyError):
            await ws.close(code=1008, reason="Invalid subscription")
            return
        if not authorized(settings, sub.token):
            await ws.close(code=1008, reason="Valid token required")
            return
        try:
            await db.get_run(run_id)
        except StoreError:
            await ws.close(code=1008, reason="Run not found")
            return
        cursor, last_tick = sub.after_seq, monotonic()
        reader = asyncio.create_task(ws.receive())
        while True:
            if reader.done():
                msg = reader.result()
                if msg["type"] != "websocket.disconnect":
                    await ws.close(code=1008, reason="Unexpected frame after subscription")
                return
            page = await db.page(run_id, cursor, 128)
            if page["items"]:
                cursor = page["next_after_seq"]
                await ws.send_json({"type": "events", "items": page["items"], "cursor": cursor})
                last_tick = monotonic()
            elif monotonic() - last_tick >= settings.heartbeat_seconds:
                await ws.send_json({"type": "heartbeat", "cursor": cursor})
                last_tick = monotonic()
            if not page["has_more"]:
                await asyncio.wait([reader], timeout=settings.poll_seconds)
            else:
                await asyncio.sleep(0)
    except (WebSocketDisconnect, OSError):
        return
    finally:
        if reader is not None and not reader.done():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
