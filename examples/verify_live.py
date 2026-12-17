"""Verify the persisted events emitted by the real CPU example on a running API."""

from __future__ import annotations

import argparse
import json
import os

import torch
from tensorlens.cli import _get
from train_cpu import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("TENSORLENS_ENDPOINT", "http://127.0.0.1:8765"))
    args = parser.parse_args()
    token = os.environ.get("TENSORLENS_TOKEN")
    torch.set_num_threads(1)
    _get(args.endpoint, "health", token)
    result = train(
        steps=35,
        capture_every=5,
        endpoint=args.endpoint,
        token=token,
        inject_nan_at=15,
        name="Live integration verification",
    )
    run_id = result["run_id"]
    assert run_id
    run = _get(args.endpoint, f"runs/{run_id}", token)
    assert run["status"] == "completed", run
    events = []
    cursor = 0
    while True:
        page = _get(args.endpoint, f"runs/{run_id}/events?after_seq={cursor}&limit=100", token)
        events += page["items"]
        if not page["has_more"]:
            break
        assert page["next_after_seq"] > cursor
        cursor = page["next_after_seq"]
    by_type = {}
    for event in events:
        by_type.setdefault(event["type"], []).append(event)
    assert not run["dropped"]
    assert by_type["run_started"] and by_type["run_finished"] and by_type["hardware_stats"]
    assert any(e["payload"]["split"] == "validation" for e in by_type["scalar_metric"])
    assert any(e["step"] == 15 and "loss" in e["payload"]["nonfinite"] for e in by_type["scalar_metric"])
    rows = [r for e in by_type["gradient_stats"] if e["step"] == 15 for r in e["payload"]["layers"]]
    assert rows and any(r["nan"] > 0 for r in rows), rows
    alerts = [e for e in by_type["diagnostic_event"] if e["step"] == 15]
    assert alerts, by_type["diagnostic_event"]
    print(
        json.dumps(
            {
                "result": result,
                "status": run["status"],
                "dropped": run["dropped"],
                "event_counts": {k: len(v) for k, v in by_type.items()},
                "step_15_diagnostics": sorted({e["payload"]["code"] for e in alerts}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
