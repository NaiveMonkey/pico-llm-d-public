from dataclasses import asdict
from collections import Counter
import json
import math
from pathlib import Path


def stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return {'mean': sum(values) / len(values), 'p50': values[math.ceil(len(values) * .5) - 1],
            'p95': values[math.ceil(len(values) * .95) - 1], 'p99': values[math.ceil(len(values) * .99) - 1]}


def report(results, elapsed, config, path):
    ok = [r for r in results if r.status == 200 and r.error is None]

    def summarize(rows):
        good = [r for r in rows if r.status == 200 and r.error is None]
        return {'count': len(rows), 'success': len(good), 'statuses': dict(Counter(str(r.status) for r in rows)),
                'latency_s': stats(r.latency for r in good), 'ttft_s': stats(r.ttft for r in good),
                'tpot_estimate_s': stats(r.tpot for r in good),
                'chunk_gap_s': stats(g for r in good for g in (r.chunk_gaps or [])),
                'output_length_mismatches': sum(r.completion_tokens != r.target_output_tokens for r in good),
                'input_length_mismatches': sum(r.prompt_tokens != r.input_tokens for r in good)}

    summary = {'elapsed_s': elapsed, **summarize(results), 'successful_rps': len(ok) / elapsed,
               'output_tokens_per_s': sum(r.completion_tokens or 0 for r in ok) / elapsed,
               'missing_usage_count': sum(r.completion_tokens is None for r in ok),
               'by_workload': {name: summarize([r for r in results if r.workload_name == name]) for name in
                               sorted({r.workload_name for r in results})}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({'config': config, 'summary': summary, 'requests': [asdict(r) for r in results]}, indent=2))
    print(json.dumps(summary, indent=2))
