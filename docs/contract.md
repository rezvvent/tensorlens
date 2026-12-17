# API and wire contract: 1

All routes below begin with `/api/v1`. POSTs use `Content-Type: application/json`. Timestamps are ISO 8601 UTC strings; sizes are bytes; durations named `*_seconds` are seconds and step_time_ms is milliseconds. Missing/non-finite values are JSON null, never bare NaN/Infinity. IDs are UUID strings and the first sequence is 1. `step` is nullable and at least zero when known.

Envelope: `{ event_id, schema_version: 1, run_id, sequence, timestamp, step, type, payload }`.

| Event type | Payload |
| --- | --- |
| run_started | project, name, description, tags, hparams, model, runtime, hardware, git |
| run_status | status (running or paused), optional reason |
| run_finished | status (completed or failed), optional reason, dropped |
| scalar_metric | metrics map (numeric or null), nonfinite names, epoch, split (train/validation/other), batch_size, units map |
| gradient_stats | layers (rows): name, shape, dtype, device, status (measured/missing/frozen/empty/unsupported), numel, finite, zeros, nan, inf, l1, l2, max_abs, mean, std, min, max, weight_l2, grad_weight_ratio, histogram (edges, counts, underflow, overflow, sampled) |
| hardware_stats | cpu (host_percent, process_percent, threads), memory (host_total_bytes, host_available_bytes, host_percent, rss_bytes), disk (usage_percent, read_bytes, write_bytes), uptime_seconds, gpus (index, name, utilization_percent, memory_used_bytes, memory_total_bytes, temperature_c, power_w, graphics_clock_mhz, memory_clock_mhz, torch_allocated_bytes, torch_reserved_bytes, torch_peak_allocated_bytes) |
| diagnostic_event | code, severity (info/warning/error), layer, observed, expected, explanation, confidence (0–1), suggested_action, context |
| heartbeat | status (running/paused), queue_size, dropped |

`POST /events` payload `{events: [...]}`. Result `{accepted, duplicates}`. Batches are transactional. First payload for a new run must contain its run_started event and may contain subsequent events. Retries reuse their event IDs and sequences. An ID reused for different content is a conflict, not a duplicate. Limits: 128 events per batch and 2 MiB maximum body; individual payload/data fields are bounded.

`GET /schema/events` returns the complete discriminated JSON Schema for ingest. `GET /health`: `{status:"ok",schema_version:1,...}`. `GET /projects`: `{items:[{name,run_count,updated_at}]}`. `GET /runs?project=...`: `{items:[run],...}`. `GET /runs/{id}`: a run with `id, project, name, description, tags, hparams, model, runtime, hardware, git, status, started_at, updated_at, finished_at, last_sequence, dropped`. Status is running, paused, completed, failed or disconnected. Running/paused that has gone silent is reported disconnected without rewriting historical events.

`GET /runs/{id}/events?after_seq=0&limit=...` returns `{items,next_after_seq,has_more}` in ascending sequence order, with optional `type`, `step_start` and `step_end`. Run and project listing use `limit`/`offset`; batch request and event-list size are different controls. `/metrics`, `/layers`, `/diagnostics` and `/hardware` use the same envelope/list shape and their corresponding event type. If the caller wants chart thinning, it may use `stride` on metric rows (and optionally filter `name` and `split`); WS resume always uses the unfiltered cursor. A cursor older than the retained database is not promised to be gap-free.

WebSocket `/ws/runs/{id}`: immediately send `{"type":"subscribe","after_seq":0,"token":"..."}` (omit token for default loopback). Server sends `{"type":"events","items":[...],"cursor":N}` and `{"type":"heartbeat","cursor":N}`. On reconnect resume from the last processed sequence; replay tolerates duplicate packets. HTTP token goes in `Authorization: Bearer ...`. Do not put credentials in the WebSocket URL. HTTP errors expose `{error:{code,message}}` with a status; no debug trace by default.
