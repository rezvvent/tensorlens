"""Start real Uvicorn, exercise the actual training/REST/WS path, restart, and optionally benchmark."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import monotonic, sleep
from urllib.request import urlopen
from uuid import uuid4

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join(
    [str(ROOT / "packages/sdk"), str(ROOT / "server"), env.get("PYTHONPATH", "")]
)
env["TENSORLENS_TOKEN"] = ""


def get(url: str, suffix: str) -> dict:
    with urlopen(url + "/api/v1/" + suffix, timeout=4) as reply:
        return json.load(reply)


@contextlib.contextmanager
def serve(port: int, db: Path, folder: Path):
    with (folder / "server.log").open("a") as out:
        app = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tensorlens.cli",
                "serve",
                "--port",
                str(port),
                "--db",
                str(db),
                "--web-dir",
                str(ROOT / "frontend/dist"),
            ],
            stdout=out,
            stderr=out,
            cwd=ROOT,
            env=env,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            end = monotonic() + 20
            while monotonic() < end:
                try:
                    if get(base, "health")["status"] == "ok":
                        break
                except OSError:
                    pass
                if app.poll() is not None:
                    raise RuntimeError((folder / "server.log").read_text())
                sleep(0.1)
            else:
                raise RuntimeError((folder / "server.log").read_text())
            yield base
        finally:
            app.terminate()
            try:
                app.wait(8)
            except subprocess.TimeoutExpired:
                app.kill()
                app.wait(5)


def pull_ws(base: str, rid: str, after: int):
    ws_url = "ws" + base[4:] + f"/api/v1/ws/runs/{rid}"
    with connect(ws_url, origin=base, open_timeout=4) as ws:
        ws.send(json.dumps(dict(type="subscribe", after_seq=after)))
        return json.loads(ws.recv(timeout=4))


def verify(folder: Path, run_bench: bool):
    db = folder / "verify.sqlite"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with serve(port, db, folder) as base:
        with urlopen(base + "/", timeout=4) as home:
            html = home.read().decode()
        assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', html)
        assert "TensorLens" in html and len(assets) >= 2
        for asset in assets:
            with urlopen(base + asset, timeout=4) as file:
                assert file.status == 200 and len(file.read()) > 512
        stamped = subprocess.check_output(
            [
                sys.executable,
                "examples/train_cpu.py",
                "--steps",
                "80",
                "--name",
                "CPU verification " + uuid4().hex[:8],
                "--inject-nan-at",
                "30",
                "--delay-ms",
                "24",
                "--endpoint",
                base,
            ],
            cwd=ROOT,
            env=env,
            text=True,
            timeout=45,
        )
        train = json.loads(stamped)
        rid = train["run_id"]
        assert train["nonfinite_steps"] == [30], train
        run = get(base, "runs/" + rid)
        assert run["status"] == "completed" and run["dropped"] == 0, run
        events = get(base, "runs/" + rid + "/events?limit=500")["items"]
        counts = dict(Counter(e["type"] for e in events))
        scalar = get(base, "runs/" + rid + "/metrics?name=loss&split=train&step_start=30&step_end=30")[
            "items"
        ]
        assert scalar[0]["payload"]["metrics"]["loss"] is None and scalar[0]["payload"]["nonfinite"] == [
            "loss"
        ]
        assert any(e["payload"]["split"] == "validation" for e in events if e["type"] == "scalar_metric")
        grad = get(base, "runs/" + rid + "/layers?step_start=30&step_end=30")["items"]
        assert any((layer["nan"] or 0) > 0 for e in grad for layer in e["payload"]["layers"])
        assert any(
            e["payload"]["layers"][0]["histogram"]["sampled"] > 0
            for e in events
            if e["type"] == "gradient_stats" and e["step"] != 30
        )
        diagnoses = get(base, "runs/" + rid + "/diagnostics")["items"]
        codes = sorted(set(e["payload"]["code"] for e in diagnoses))
        assert {"nonfinite_loss", "nonfinite_gradient"}.issubset(codes)
        hw = get(base, "runs/" + rid + "/hardware")["items"]
        assert hw and hw[-1]["payload"]["memory"]["rss_bytes"] > 0
        ws_a = pull_ws(base, rid, 0)
        assert ws_a["type"] == "events" and ws_a["items"][0]["sequence"] == 1
        after = events[-2]["sequence"]
        ws_b = pull_ws(base, rid, after)
        assert ws_b["type"] == "events" and [e["sequence"] for e in ws_b["items"]] == [events[-1]["sequence"]]
        with contextlib.closing(sqlite3.connect(db)) as sql:
            wal = sql.execute("PRAGMA journal_mode").fetchone()[0]
        assert wal == "wal"
        print(
            json.dumps(
                {
                    "result": "pass",
                    "train": train,
                    "api_run_status": run["status"],
                    "dropped": run["dropped"],
                    "persisted_events_by_type": counts,
                    "diagnostic_codes": codes,
                    "db_journal_mode": wal,
                    "ws_replay_after_sequence": after,
                    "ws_replayed": [e["sequence"] for e in ws_b["items"]],
                    "dashboard_assets_served": len(assets),
                },
                indent=2,
            ),
            flush=True,
        )
        if run_bench:
            out = subprocess.check_output(
                [
                    sys.executable,
                    "benchmarks/overhead.py",
                    "--steps",
                    "200",
                    "--width",
                    "256",
                    "--repeat",
                    "5",
                    "--endpoint",
                    base,
                ],
                cwd=ROOT,
                env=env,
                text=True,
                timeout=120,
            )
            (folder / "benchmark.json").write_text(out)
            print(out, flush=True)
    with serve(port, db, folder) as base:
        assert get(base, "runs/" + rid)["status"] == "completed"
        assert len(get(base, "runs/" + rid + "/events?limit=500")["items"]) == len(events)
        print("PASS: run and all events survived the Uvicorn restart.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Keep a separate verification database and logs at this path."
    )
    args = parser.parse_args()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        verify(folder, args.benchmark)
    else:
        with tempfile.TemporaryDirectory() as d:
            verify(Path(d), args.benchmark)


if __name__ == "__main__":
    main()
