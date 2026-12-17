import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from app.main import create_app
from app.services import Settings
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def test_persistence_history_and_resume(tmp_path: Path):
    path = tmp_path / "data.sqlite"
    run = str(uuid4())

    def build(seq, kind, payload, step=None):
        return dict(
            event_id=str(uuid4()),
            schema_version=1,
            run_id=run,
            sequence=seq,
            timestamp="2026-01-10T18:12:03Z",
            step=step,
            type=kind,
            payload=payload,
        )

    started = build(
        1,
        "run_started",
        dict(
            project="tests",
            name="first run",
            tags=[],
            hparams={"api_key": "private", "lr": 0.1},
            model={},
            runtime={},
            hardware={},
            git={},
        ),
    )
    scalar = build(
        3, "scalar_metric", dict(metrics={"loss": 1.8, "lr": 0.1}, split="train", nonfinite=[], units={}), 1
    )
    finished = build(4, "run_finished", dict(status="completed", dropped=1))
    settings = Settings(db_path=str(path), token="testtoken", heartbeat_seconds=0.1, poll_seconds=0.01)
    base = "/api/v1"
    auth = {"Authorization": "Bearer testtoken"}
    url = f"{base}/runs/{run}"
    ws = f"ws://127.0.0.1{base}/ws/runs/{run}"
    with TestClient(create_app(settings), headers=auth, base_url="http://127.0.0.1") as client:
        assert client.get(base + "/health").json()["status"] == "ok"
        assert client.get(base + "/schema/events").json()["title"] == "EventBatch"
        assert client.post(base + "/events", json={"events": [started, scalar]}).json() == {
            "accepted": 2,
            "duplicates": 0,
        }
        assert client.post(base + "/events", json={"events": [started, scalar]}).json() == {
            "accepted": 0,
            "duplicates": 2,
        }
        assert client.post(base + "/events", json={"events": [{**scalar, "step": 2}]}).status_code == 409
        assert (
            client.post(
                base + "/events", json={"events": [finished, {**finished, "run_id": str(uuid4())}]}
            ).status_code
            == 409
        )
        assert client.get(url).json()["status"] == "running"
        assert client.get(url).json()["hparams"]["api_key"] == "[REDACTED]"
        assert (
            client.get(url + "/metrics", params={"name": "loss", "split": "train", "step_start": 1}).json()[
                "items"
            ][0]["sequence"]
            == 3
        )
        assert client.get(url + "/metrics", params={"name": "missing"}).json()["items"] == []
        assert client.get(url + "/events", params={"limit": 1}).json()["has_more"] is True
        assert client.get(base + "/projects").json()["items"][0]["run_count"] == 1
        with client.websocket_connect(ws) as conn:
            conn.send_json({"type": "subscribe", "after_seq": 1, "token": "testtoken"})
            assert conn.receive_json()["cursor"] == 3
            assert conn.receive_json() == {"type": "heartbeat", "cursor": 3}
            assert client.post(base + "/events", json={"events": [finished]}).json()["accepted"] == 1
            for _ in range(20):
                frame = conn.receive_json()
                if frame["type"] == "events":
                    assert frame["cursor"] == 4
                    break
            else:
                pytest.fail("No events frame arrived after ingest")
        with pytest.raises(WebSocketDisconnect) as failure:
            with client.websocket_connect(ws) as conn:
                conn.send_json({"type": "subscribe"})
                conn.receive_json()
        assert failure.value.code == 1008

    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("SELECT version_num FROM alembic_version").fetchone()[0] == "001"

    with TestClient(create_app(settings), headers=auth, base_url="http://127.0.0.1") as client:
        assert client.get(url).json()["status"] == "completed"
        assert (
            client.get(url + "/events", params={"after_seq": 3}).json()["items"][0]["type"] == "run_finished"
        )
        with client.websocket_connect(ws) as conn:
            conn.send_json({"type": "subscribe", "after_seq": 3, "token": "testtoken"})
            assert [e["sequence"] for e in conn.receive_json()["items"]] == [4]


def test_ingestion_rejects_bad_requests(tmp_path):
    with TestClient(
        create_app(Settings(db_path=str(tmp_path / "data.sqlite"), token="x")), base_url="http://127.0.0.1"
    ) as client:
        root = "/api/v1"
        auth = {"Authorization": "Bearer x"}
        assert client.get(root + "/runs").status_code == 401
        assert client.get(root + "/runs", headers={**auth, "Host": "invalid.example"}).status_code == 400
        assert (
            client.get(root + "/runs", headers={**auth, "Origin": "http://other.example"}).status_code == 403
        )
        assert client.post(root + "/events", content=b"x", headers=auth).status_code == 415
        assert (
            client.post(root + "/events", json={"events": [{"anything": "bad"}]}, headers=auth).status_code
            == 422
        )
        assert (
            client.post(
                root + "/events",
                content=b"x" * (2 * 1024 * 1024 + 1),
                headers={**auth, "Content-Type": "application/json"},
            ).status_code
            == 413
        )
        assert client.get(root + "/runs/123", headers=auth).json()["error"]["code"] == "invalid_request"
