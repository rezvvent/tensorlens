"""Deterministic CPU training against labeled synthetic examples, with real tensor telemetry."""

from __future__ import annotations

import argparse
import math
import os
import time
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn


def setup(seed: int, width: int):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(4096, 32, generator=generator)
    w = torch.randn(32, 4, generator=generator)
    y = (x @ w + 0.1 * torch.randn(4096, 4, generator=generator)).argmax(dim=1)
    model = nn.Sequential(
        nn.Linear(32, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 4)
    )
    return model, torch.optim.SGD(model.parameters(), lr=0.075), x[:-512], y[:-512], x[-512:], y[-512:]


def train(
    steps: int = 120,
    batch: int = 128,
    seed: int = 7,
    width: int = 128,
    capture_every: int = 10,
    endpoint: str = "http://127.0.0.1:8765",
    token: str | None = None,
    inject_nan_at: int | None = None,
    monitoring: bool = True,
    name: str = "CPU classifier",
    step_delay: float = 0,
    validation_every: int = 20,
) -> dict[str, Any]:
    model, optimizer, x, y, xv, yv = setup(seed, width)

    if monitoring:
        from tensorlens import Monitor

        context = Monitor(
            model,
            optimizer,
            project="tensorlens-example",
            run_name=name,
            capture_every=capture_every,
            endpoint=endpoint,
            token=token,
            description="Four-class synthetic data, real eager CPU SGD",
            tags=["cpu", "example"],
            hparams={"batch_size": batch, "width": width, "seed": seed},
        )
    else:
        context = nullcontext()

    batches_per_epoch = len(x) // batch
    loss_value = accuracy = float("nan")
    bad_steps: list[int] = []
    with context as monitor:
        start = time.perf_counter()
        for step in range(1, steps + 1):
            tick = time.perf_counter()
            i = ((step - 1) % batches_per_epoch) * batch
            features, labels = x[i : i + batch], y[i : i + batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = nn.functional.cross_entropy(logits, labels)
            if step == inject_nan_at:
                loss = loss * float("nan")  # Actual autograd non-finite loss and parameter gradients.
            loss.backward()
            if monitor is not None:
                monitor.capture_gradients(step=step)
            loss_value = float(loss.detach())
            accuracy = float((logits.detach().argmax(dim=1) == labels).float().mean())
            if math.isfinite(loss_value):
                optimizer.step()
            else:
                bad_steps.append(step)  # Deliberately skip this update so later steps still train.
            epoch = (step - 1) // batches_per_epoch + 1
            if monitor is not None:
                monitor.log(
                    step=step,
                    loss=loss_value,
                    accuracy=accuracy,
                    learning_rate=optimizer.param_groups[0]["lr"],
                    epoch=epoch,
                    batch_size=batch,
                    samples=batch,
                    total_steps=steps,
                    step_time_ms=1_000 * (time.perf_counter() - tick),
                )
            if validation_every and (step % validation_every == 0 or step == steps):
                with torch.no_grad():
                    v = model(xv)
                    score = float((v.argmax(dim=1) == yv).float().mean())
                    vloss = float(nn.functional.cross_entropy(v, yv))
                if monitor is not None:
                    monitor.log(
                        step=step,
                        loss=vloss,
                        accuracy=score,
                        epoch=epoch,
                        split="validation",
                        batch_size=len(xv),
                    )
            if step_delay:
                time.sleep(step_delay)
        loop_seconds = time.perf_counter() - start
    return {
        "run_id": str(monitor.run_id) if monitor is not None else None,
        "steps": steps,
        "loss": loss_value if math.isfinite(loss_value) else None,
        "accuracy": accuracy,
        "nonfinite_steps": bad_steps,
        "loop_seconds": loop_seconds,
        "parameter_checksum": float(sum(p.detach().double().sum().item() for p in model.parameters())),
    }


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("TENSORLENS_ENDPOINT", "http://127.0.0.1:8765"))
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--capture-every", type=int, default=10)
    parser.add_argument("--inject-nan-at", type=int, help="Positive gradient-capture step, e.g. 30.")
    parser.add_argument(
        "--delay-ms", type=float, default=40, help="Pacing for live viewing, not benchmarked."
    )
    parser.add_argument("--name", default="CPU classifier")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.batch <= 3584 or args.capture_every < 1 or args.delay_ms < 0:
        parser.error("Invalid steps, batch, capture interval, or delay")
    if args.inject_nan_at is not None and (
        not 1 <= args.inject_nan_at <= args.steps or args.inject_nan_at % args.capture_every
    ):
        parser.error("--inject-nan-at must be a capture step within the run")
    torch.set_num_threads(1)
    print(
        json.dumps(
            train(
                steps=args.steps,
                batch=args.batch,
                capture_every=args.capture_every,
                endpoint=args.endpoint,
                token=os.environ.get("TENSORLENS_TOKEN"),
                inject_nan_at=args.inject_nan_at,
                name=args.name,
                step_delay=args.delay_ms / 1000,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
