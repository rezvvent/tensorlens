"""Paired CPU benchmark. Start an actual TensorLens API first."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from tensorlens.cli import _get  # noqa: E402
from train_cpu import train  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("TENSORLENS_ENDPOINT", "http://127.0.0.1:8765"))
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--capture-every", type=int, default=10)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if min(args.repeat, args.steps, args.width, args.capture_every) < 1 or not 1 <= args.batch <= 3584:
        parser.error("Positive arguments required; batch must fit the example data")
    token = os.environ.get("TENSORLENS_TOKEN")
    torch.set_num_threads(1)
    _get(args.endpoint, "health", token)
    kw = dict(
        steps=args.steps,
        batch=args.batch,
        width=args.width,
        capture_every=args.capture_every,
        endpoint=args.endpoint,
        token=token,
        validation_every=0,
    )
    train(**(kw | {"steps": min(args.steps, 32)}), monitoring=False)
    train(**(kw | {"steps": min(args.steps, 32)}), name="Benchmark warm-up")
    runs = []
    for i in range(args.repeat):
        results = {}
        for active in (False, True) if i % 2 == 0 else (True, False):
            start = time.perf_counter()
            result = train(**kw, monitoring=active, name=f"Benchmark round {i + 1}")
            results[active] = (result, time.perf_counter() - start)
        (base, base_total), (sdk, sdk_total) = results[False], results[True]
        for key in ("parameter_checksum", "loss", "accuracy"):
            assert base[key] == sdk[key], f"Monitoring changed {key}"
        persisted = _get(args.endpoint, f"runs/{sdk['run_id']}", token)
        if persisted["status"] != "completed":
            raise RuntimeError(f"Unfinished API run: {persisted['status']}")
        runs.append(
            {
                "baseline_s": base["loop_seconds"],
                "monitored_s": sdk["loop_seconds"],
                "baseline_total_s": base_total,
                "monitored_total_s": sdk_total,
                "overhead_pct": 100 * (sdk["loop_seconds"] / base["loop_seconds"] - 1),
                "persisted_events_sequence": persisted["last_sequence"],
                "dropped": persisted["dropped"],
            }
        )
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "torch": torch.__version__,
                "python": platform.python_version(),
                "torch_threads": torch.get_num_threads(),
                **vars(args),
                "samples": runs,
                "median_baseline_s": statistics.median(r["baseline_s"] for r in runs),
                "median_monitored_s": statistics.median(r["monitored_s"] for r in runs),
                "median_paired_overhead_pct": statistics.median(r["overhead_pct"] for r in runs),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
