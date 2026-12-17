from __future__ import annotations

import math
import threading
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic, sleep

import pytest
import torch
from tensorlens import DiagnosticConfig, Monitor, MonitorConfig
from tensorlens.collectors.gradients import capture
from tensorlens.core.run import clean_metadata
from tensorlens.diagnostics import DiagnosticsEngine
from tensorlens.events import EventBatch, GradientRow
from tensorlens.hooks import HookManager


class Holder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.values = torch.nn.Parameter(torch.ones(6))
        self.alias = self.values
        self.empty = torch.nn.Parameter(torch.empty(0))
        self.frozen = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        self.missing = torch.nn.Parameter(torch.zeros(2))
        self.sparse = torch.nn.Embedding(10, 4, sparse=True)


@pytest.fixture()
def sink():
    batch: list[list[dict]] = []
    calls = threading.Event()
    release = threading.Event()
    release.set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/api/v1/events"
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            data = EventBatch.model_validate_json(raw)
            batch.append([e.model_dump(mode="json") for e in data.events])
            calls.set()
            release.wait(5)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", batch, calls, release
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        t.join(1)


def test_gradient_exact_finite_and_statuses():
    m = Holder()
    m.values.grad = torch.tensor([3, -4, 0, float("nan"), float("inf"), -float("inf")])
    m.sparse(torch.tensor([2])).sum().backward()
    rows = {r.name: r for r in capture(m, MonitorConfig())}
    assert "alias" not in rows
    row = rows["values"]
    assert row.finite == 3 and row.zeros == 1 and row.nan == 1 and row.inf == 2
    assert row.l1 == 7 and row.l2 == 5 and row.max_abs == 4 and row.min == -4 and row.max == 3
    assert row.mean == pytest.approx(-1 / 3) and row.std == pytest.approx(2.86744175568)
    assert row.weight_l2 == pytest.approx(math.sqrt(6)) and row.grad_weight_ratio == pytest.approx(
        5 / math.sqrt(6)
    )
    assert row.histogram and row.histogram.sampled == sum(row.histogram.counts) == 3
    assert [rows[x].status for x in ("empty", "frozen", "missing", "sparse.weight")] == [
        "empty",
        "frozen",
        "missing",
        "unsupported",
    ]
    torch.testing.assert_close(
        m.values.grad, torch.tensor([3, -4, 0, float("nan"), float("inf"), -float("inf")]), equal_nan=True
    )


def test_filter_bfloat_and_histogram_bound():
    m = torch.nn.Linear(8, 3, dtype=torch.bfloat16)
    m(torch.ones(1, 8, dtype=torch.bfloat16)).sum().backward()
    rows = capture(m, MonitorConfig(include=("wei*",), exclude=("bias",), histogram_samples=7))
    assert len(rows) == 1 and rows[0].name == "weight"
    assert rows[0].l2 == pytest.approx(math.sqrt(24))
    assert rows[0].histogram and 1 <= rows[0].histogram.sampled <= 7
    assert sum(rows[0].histogram.counts) == rows[0].histogram.sampled


def test_training_unchanged_lifecycle_and_hooks(sink):
    endpoint, batches, _, _ = sink
    torch.set_num_threads(1)

    def run(observe):
        torch.manual_seed(2026)
        model = torch.nn.Linear(6, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.04, momentum=0.9)
        ctx = (
            Monitor(
                model,
                opt,
                "project",
                "run",
                capture_every=1,
                endpoint=endpoint,
                config=MonitorConfig(collect_hardware=False, batch_interval=0.01),
                hparams={"api_key": "do-not-keep", "alpha": 2},
            )
            if observe
            else nullcontext()
        )
        series = []
        removed = []

        class Handle:
            def remove(self):
                removed.append(True)

        with ctx as mon:
            if mon:
                mon.hooks.add(Handle())
                assert mon.start() is mon
            for step in range(1, 7):
                x = torch.randn(7, 6)
                opt.zero_grad()
                loss = model(x).square().mean()
                loss.backward()
                if mon:
                    if step == 2:
                        mon.pause()
                    if step == 3:
                        mon.resume()
                    mon.capture_gradients(step=step)
                opt.step()
                if mon:
                    mon.log(step=step, loss=loss.detach(), batch_size=7, epoch=1, custom_metrics={"foo": 2.5})
                series.append(loss.item())
        if observe:
            assert ctx.status == "completed" and ctx.close() and ctx.dropped_events == 0
            assert removed == [True]
        return series, [p.detach().clone() for p in model.parameters()], torch.random.get_rng_state()

    a, aw, rnga = run(False)
    b, bw, rngb = run(True)
    assert a == b
    for v, w in zip(aw, bw, strict=True):
        assert torch.equal(v, w)
    assert torch.equal(rnga, rngb)
    events = [e for group in batches for e in group]
    assert [e["sequence"] for e in events] == list(range(1, len(events) + 1))
    assert [e["payload"]["status"] for e in events if e["type"] == "run_status"] == ["paused", "running"]
    assert [e["step"] for e in events if e["type"] == "scalar_metric"] == [1, 3, 4, 5, 6]
    assert events[0]["payload"]["hparams"]["api_key"] == "[redacted]"
    assert [e["type"] for e in events].count("run_started") == 1
    assert [e["type"] for e in events].count("run_finished") == 1
    assert events[-1]["type"] == "run_finished"


def test_full_queue_is_bounded_and_prioritizes_diagnostics(sink):
    endpoint, batches, called, release = sink
    release.clear()
    cfg = MonitorConfig(
        endpoint=endpoint,
        queue_capacity=4,
        batch_size=1,
        batch_interval=0.005,
        request_timeout=1.0,
        max_attempts=1,
        collect_hardware=False,
        shutdown_timeout=2,
    )
    mon = Monitor(torch.nn.Linear(1, 1), config=cfg).start()
    try:
        assert called.wait(2)
        t = monotonic()
        for i in range(200):
            mon.log(step=i, loss=float(i))
        mon.log(step=200, loss=float("nan"))
        assert monotonic() - t < 0.45
        assert mon.transport.buffer.state()[0] <= cfg.queue_capacity + cfg.batch_size
        assert mon.dropped_events > 100
    finally:
        release.set()
        assert mon.close() is False
    types = [e["type"] for group in batches for e in group]
    assert types[0] == "run_started" and types[-1] == "run_finished" and "diagnostic_event" in types
    assert (
        next(e for group in batches for e in group if e["type"] == "run_finished")["payload"]["dropped"] > 0
    )


def test_no_server_failure_and_bounded_close():
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = MonitorConfig(
        endpoint=f"http://127.0.0.1:{port}",
        batch_interval=0.02,
        request_timeout=0.1,
        max_attempts=5,
        shutdown_timeout=0.12,
        queue_capacity=8,
        collect_hardware=False,
    )
    m = Monitor(torch.nn.Linear(1, 1), config=config)
    t = monotonic()
    with pytest.raises(RuntimeError, match="real training failure"):
        with m:
            m.log(step=1, loss=1.0)
            raise RuntimeError("real training failure")
    assert m.status == "failed" and monotonic() - t < 0.65
    for _ in range(15):
        if not m.transport._worker.is_alive():
            break
        sleep(0.02)
    assert not m.transport._worker.is_alive() and m.dropped_events > 0


def test_diagnostics_warmup_and_dedup():
    cfg = DiagnosticConfig(warmup_steps=3, cooldown_steps=4, consecutive=2)
    d = DiagnosticsEngine(cfg)
    row = GradientRow(name="l.weight", numel=1, status="measured", finite=1, zeros=1, nan=0, inf=0, l2=0.0)
    assert not d.gradients(1, [row]) and not d.gradients(3, [row])
    assert [x.code for x in d.gradients(4, [row])] == ["vanishing_gradient"]
    assert not d.gradients(5, [row])
    assert [x.code for x in d.gradients(8, [row])] == ["vanishing_gradient"]
    assert [x.code for x in d.scalars(1, ["loss"])] == ["nonfinite_loss"]
    assert not d.scalars(2, ["loss"])
    assert [x.code for x in d.scalars(5, ["loss"])] == ["nonfinite_loss"]
    assert clean_metadata({"password": "secret", "deep": {"abc": 2}, "note": "token=myvalue"}) == {
        "password": "[redacted]",
        "deep": {"abc": 2},
        "note": "[redacted]",
    }


def test_no_placeholder_phase_two_api():
    mon = Monitor(torch.nn.Linear(1, 1))
    assert (
        not hasattr(mon, "capture_activations")
        and not hasattr(mon, "profile")
        and not hasattr(mon, "snapshot")
    )
    manager = HookManager()
    manager.clear()
    with pytest.raises(ValueError):
        MonitorConfig(endpoint="http://nonlocal.example")
