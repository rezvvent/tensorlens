# TensorLens

TensorLens shows what is happening inside an eager PyTorch training run. You can compare training and validation loss, inspect a layer's gradients, and see which step first produced a NaN. The SDK sends those observations to a local FastAPI server, which keeps the history in SQLite and streams updates to the dashboard.

TensorLens is at **0.1.0, Phase 1**. It is designed for one operator on their own machine. It does not patch the optimizer or store training examples, raw tensors, or checkpoints.

[Setup in Russian](docs/README.ru.md) · [API contract](docs/contract.md) · [Test and benchmark results](docs/verification.md)

![TensorLens dashboard showing training and validation loss from the CPU example](docs/dashboard.jpg)

## Run it locally

You need Python 3.11 or newer, PyTorch 2.x, and Node.js 22 to build the dashboard. A CPU is enough for the example. Run the commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'torch>=2.2,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[server]'
npm ci --prefix frontend
npm run build --prefix frontend
tensorlens serve
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. If you already have PyTorch installed, skip the separate install. If the CPU index does not provide a wheel for your platform, use [PyTorch's installation instructions](https://pytorch.org/get-started/locally/) to choose a build. The optional `nvidia` extra adds NVML support; it does not install a GPU driver.

Open [127.0.0.1:8765](http://127.0.0.1:8765/). In a second terminal, activate the same environment and run:

```bash
python examples/train_cpu.py --inject-nan-at 30
```

The example trains a small classifier on generated data. At step 30 it creates a real non-finite loss; the backward pass produces non-finite gradients. The example skips that optimizer update so you can keep watching the rest of the run. Open **Diagnostics** to see the loss and the affected parameters. Omit `--inject-nan-at` for the normal training path. **Pause view** freezes the display without pausing the training process or data collection.

If the dashboard is missing, rebuild the frontend from the repository root or pass its output directory with `tensorlens serve --web-dir frontend/dist`. A standalone Python wheel includes the SDK and server code but leaves the frontend build separate.

## Add it to a training loop

Call `capture_gradients` after backward, while the gradients are still available. The only required additions to an existing loop are the monitor, the capture call, and the metrics you choose to log.

```python
from tensorlens import Monitor, MonitorConfig

config = MonitorConfig(capture_every=10, include=("encoder.*", "*head*"))

with Monitor(
    model,
    optimizer,
    project="image-classifier",
    run_name="baseline",
    config=config,
) as monitor:
    for step, (inputs, targets) in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), targets)
        loss.backward()

        monitor.capture_gradients(step=step)
        optimizer.step()

        monitor.log(
            step=step,
            loss=loss.detach(),
            learning_rate=optimizer.param_groups[0]["lr"],
            batch_size=len(inputs),
        )
```

Change the `include` patterns to match your parameter names, or leave them out to sample all eligible parameters. For validation, call `monitor.log(step=step, loss=val_loss, accuracy=val_acc, split="validation")`. Additional numeric keyword arguments become metrics. If you have reliable step timings, pass `step_time_ms`; with a sample or token count and optionally `total_steps`, the SDK can report throughput and an ETA.

With AMP, call `scaler.unscale_(optimizer)` before capture. Place capture before clipping to see unclipped gradients, or after clipping if you want to inspect what reaches the optimizer. With gradient accumulation, capture once per optimizer step, not after each microbatch.

The context manager starts and finishes the run. A caller that manages its own lifecycle can use `start()`, `pause()`, `resume()`, and `close()`. SDK pause stops training metric collection but does not stop training; hardware sampling and heartbeats continue. `flush(timeout)` waits up to the timeout and returns `False` on an incomplete drain or a recorded drop.

## What you can inspect

| View | Data |
| --- | --- |
| Overview | Loss, accuracy, learning rate, step timing, throughput, and your own numeric metrics by split. |
| Gradient layers | Norms, range, mean, standard deviation, exact zero and NaN/Inf counts, gradient-to-weight norm ratio, and a sampled histogram for each named parameter. |
| Hardware | Host and process CPU and RAM, disk activity, uptime, and NVIDIA counters when NVML is available. PyTorch allocation and reservation are separate from device-wide VRAM. Missing counters appear as N/A. |
| Diagnostics | Non-finite loss or gradients, repeated tiny or large gradients, sustained slow steps, and high device VRAM. Each warning includes the trigger, threshold or expectation, and a suggested check. |

Shared parameters are counted once. Frozen parameters, empty parameters, and parameters without gradients have their own status; their presence alone is not an error. Sparse gradients and unsupported devices are reported without a dense conversion. The diagnostics are heuristics, so a warning is a reason to inspect the run, not proof of a broken model.

## How data flows

```text
PyTorch loop > collectors and local rules > bounded queue > HTTP batches
                                                           |
                                                        FastAPI
                                                           |
                                                    SQLite in WAL mode
                                                           |
                                                  REST and resumable WS
                                                           |
                                                     React dashboard
```

The training loop does not wait for HTTP requests. It does perform sampled tensor reductions, and CUDA summaries or scalar reads can synchronize the device. When connectivity is poor and the queue fills, run lifecycle and diagnostic events take priority over bulk telemetry. Dropped events are counted; sequences are ordered but can have gaps. There is no on-disk SDK spool. The browser reconnects from its last cursor and can fill in events the server has already saved.

For smaller workloads, start with a larger `capture_every`, increase `scalar_every`, restrict `include`, or set `histogram_samples=0`. Use the benchmark on your own model before treating any overhead figure as representative.

## CLI, API, and access

```bash
tensorlens doctor
tensorlens status
tensorlens projects
tensorlens runs --project image-classifier
tensorlens serve --db run-history.sqlite --port 8765
```

The HTTP API starts at `/api/v1`. There are endpoints for projects, runs, scalar metrics, gradients, hardware, and diagnostics. Ingest uses `POST /api/v1/events`; the event schema is at `/api/v1/schema/events`. The dashboard uses `/api/v1/ws/runs/{id}` for replay and live updates. Open `/docs` on the running server for the interactive REST documentation. See [the wire contract](docs/contract.md) for cursors, filters, body limits, and error responses.

By default, the server listens only on loopback. Keep that default unless you need remote access. For a remote deployment, set `TENSORLENS_TOKEN`, use an explicit `TENSORLENS_ALLOWED_HOSTS` list, and terminate TLS at a reverse proxy. Set `TENSORLENS_ORIGINS` to exact origins only when needed. The SDK refuses plain HTTP for non-loopback endpoints. Enter the token in the dashboard's **API access** dialog; it is not placed in the URL. This is a single-operator token, not per-user authentication or a multi-tenant boundary.

SQLite stores metrics and metadata, not arbitrary objects. Common secret fields are redacted, but do not put credentials in project names, tags, or metric labels. There is no automatic retention in this version. Back up or rotate the database with normal SQLite tooling.

A [Dockerfile](Dockerfile) and [Compose configuration](docker-compose.yml) are included for a local, token-protected deployment. Docker was not available for verification in the reference run.

## Tests and performance

```bash
python -m pip install '.[server,test]'
python -m pytest -q
ruff check packages/sdk/tensorlens server/app tests examples benchmarks scripts
npm run build --prefix frontend
python scripts/verify_live.py
python scripts/verify_live.py --benchmark
```

The reference run passed **9 Python tests**, Ruff, targeted mypy checks for the event contract and config, and a strict TypeScript build. A real 80-step CPU run wrote **104 events with zero drops**. The NaN at step 30 was detected, the WebSocket resumed from the last cursor, and SQLite kept the run after the server restarted. The dashboard was checked in Chromium against the running API.

The five-pair CPU benchmark measured a median loop overhead of **+41.5%** on a small classifier. The target of under 5% was not met. The measured loss, accuracy, and parameter checksum matched with and without monitoring. See the [benchmark conditions and raw samples](docs/verification.md). CUDA and Docker were not verified in that environment.

## Source layout and next steps

- `packages/sdk/tensorlens/`: monitoring, collectors, rules, transport, configuration, and CLI.
- `server/app/`: FastAPI routes, WebSocket replay, async SQLAlchemy storage, and Alembic migrations.
- `frontend/`: strict TypeScript dashboard using React, Vite, Tailwind, Zustand, and uPlot.
- `examples/`, `benchmarks/`, `tests/`: runnable training example and checks.

This release does not include weight or activation snapshots, model graphs, run comparison, export, profiling, or distributed integrations. See the [roadmap](docs/roadmap.md) for those plans and [architecture notes](docs/architecture.md) for the boundaries between components.

Licensed under [Apache 2.0](LICENSE).
