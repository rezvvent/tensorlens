# TensorLens v1: architecture and scope

TensorLens is a single-operator, local-first observability tool for eager PyTorch. The training process, API/storage process, and browser are separate. No keys, tensors, model state, arbitrary code, or pickles travel through the wire contract. SQLite stores only scalar metrics, bounded per-layer statistics/histograms, hardware summaries, lifecycle and diagnostics.

```text
eager PyTorch → Monitor → collectors + diagnostics → bounded buffer
                                      FastAPI ← worker thread / HTTP batches
                                            → SQLite WAL → REST + cursor WS → React
```

The caller captures gradients after backward (and AMP unscale) at an optimizer-step boundary, before optimizer.step or explicitly after clipping when interested in the clipped values. No autograd hooks are required in v1; HookManager owns only hooks a future integration explicitly registers. The application never mutates the model, weights, RNG, or gradients. CUDA summaries are packed before a per-device host read; selected gradient samples may synchronize, as may tensor-valued scalars. CPU/GPU device metadata is best effort. Surviving messages keep their original sequence order; prior accepted events may be retried idempotently. The 256-entry default queue prefers run start/finish and status over diagnostics, scalars, gradient samples and finally hardware/heartbeats; FIFO is preserved for surviving events. When all entries are higher priority the new event is dropped. A sorted sequence is monotonic per run, but not guaranteed gapless (bounded queue/retries); event IDs and run-scoped sequences give idempotent writes. No guarantees of delivery after a process crash: this phase has no disk spool.

## Components and trust

- **SDK**: typed config and wire contract; run lifecycle; bounded prioritized queue and retry thread; scalars, gradient statistics, resource sampling and local rules. No imports of the server or frontend from the SDK; wire types are usable without PyTorch.
- **Server**: stateless named/versioned endpoints, input limits, optional token, transactional indexed events, SQLAlchemy + Alembic + SQLite WAL. Runs/project status modeled independently from charts. Connection-scoped resume cursor; clients can backfill the same cursor via REST. One operator per deployment, not a multi-tenant boundary.
- **Browser**: REST snapshot + WS catch-up; bounded data, uPlot live traces, Zustand view state, accessible styling with Tailwind utilities and local CSS, disconnect/error/empty states, chart review pause distinct from training. No third-party data destinations.
- **CLI**: configure and run the local backend, check installation/reachability, list projects/runs. Native/default listen host is 127.0.0.1. Remote exposure requires a token, explicit origins when split across domains, TLS termination, and firewall limits.

## Deferred

Phase 2: sampled weights/activations, FX graph with clearly labeled fallbacks, comparisons and exports. Phase 3: profiler trace timeline and benchmark suite, richer recommendations. Phase 4: DDP and framework integrations (HF, Lightning), plugin contracts and distributed ingest. No stub public methods claim these features.
