# Evidence boundary

Stage one reviewed directory per independent window here. Keep raw capture,
host identifiers, absolute paths, tokens, complete logs and prompts under ignored
`artifacts/` only. Check CSV labels and client summaries before copying.
Use alphanumeric run names with dashes or underscores.

- `series.csv`: timestamp (Unix seconds), job, metric, labels (JSON), value.
- `window.json`: topology, case, concurrency, start/end, failed turns.
- `turns.jsonl`: sanitized step usage, read counts, elapsed times and errors.
- Add reviewed device, engine revision, limits, version and workload metadata.
  Preserve separate windows across process restarts. Identify manual overrides.
- Include isolated hop records (request alias, source, destination, prefix alias,
  prompt tokens, backend), measured counter deltas, evictions and actual rejection
  examples when observed. Mark absent measurements unavailable, not zero.

No GPU results are bundled yet. Never infer an individual hop from a busy interval.
