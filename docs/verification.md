# Verification — TensorLens 0.1.0

2026-12-17, Linux x86_64, Python 3.12.16, official CPU PyTorch 2.16.0+cpu, Node 24, Vite 6.4.6. Test data are generated in the example; no real user data.

| Check | Result |
| --- | --- |
| Python tests | See [pytest](results/pytest.txt). SDK lifecycle/hook cleanup, exact finite statistics, missing/frozen/shared/empty/sparse and CPU bfloat16, training and RNG equality, backpressure, offline timeout and worker shutdown, warmup/cooldown, authentication/limits, persistence and reconnect. |
| Ruff, strict TypeScript and targeted mypy | See [lint](results/ruff.txt) [production build](results/frontend-build.txt), and [mypy for wire/schema config](results/mypy.txt). |
| Actual end-to-end | 80 CPU training steps; NaN at step 30, loss and gradient diagnostics appeared. 104 events, 0 drops; SQLite WAL; WS resumed after sequence 103 and delivered 104; the run and event history survived restart. Final loss 1.021949, accuracy 70.31%. [Output](results/live-check.txt). |
| Browser | Cloud Chromium with live REST/WS and a real CPU run. Selected run, opened diagnostics for step 30, checked gradient histogram and process RSS, paused/resumed the display, and verified switching light/dark. Preview is not an external deployment. |
| NVIDIA/CUDA, AMP, containers | Implemented capability checks/instructions; no compatible accelerator or Docker runtime was available to verify those paths. No performance guarantee or public production security claim. |
| Packaging | Wheel/sdist built locally. No public repo, hosting deployment, or upload to PyPI. |

## CPU overhead

Five paired runs, alternating order after warmups, single Torch thread, width 256, batch 128, 200 optimizer steps, gradients every 10, scalars every step, SDK and API on the same cloud machine. Tail drain and setup are excluded from loop overhead; total times, drop counts, and each individual pair are preserved. Loss, accuracy, and parameter checksum matched exactly in all pairs.

| Code | Median baseline loop | Median monitored loop | Median paired overhead |
| --- | ---: | ---: | ---: |
| Before aggregation improvements | 0.352 s | 0.947 s | +120.5% |
| Final optimized SDK/storage | 0.475 s | 0.658 s | **+41.5%** |

The 5% goal was **not met** for this small CPU workload; fast baseline and shared resource scheduling matter. The experiment demonstrates the limitation, not universal overhead. Tune capture intervals or disable histograms for performance-sensitive runs and benchmark the target hardware. [Initial samples](results/overhead-before-optimization.json), [final samples](results/overhead-final.json). The benchmark flags CPU differences rather than claiming any CUDA numbers.

## Known limits

No checkpoints, activation capture, snapshots, profiler, FX/training graph, comparisons, export, distributed adapters or public multi-user tenancy. No reliable delivery after termination or offline spool; queue drop totals are a best-effort report, and transport losses after writing the last heartbeat can be visible only in the SDK. No automatic DB retention. The browser caps retained events per type and shows a recent history window; all persisted data are still available via REST pages. Dedicated generated end-to-end script checks live API/WS and static assets; browser controls were exercised on the preview, not via a CI-hosted browser or unsupported mobile hardware.

[Снимок конечной сборки в Chromium](dashboard.jpg) показывает uPlot и поток `live` по реальным событиям CPU-примера.
