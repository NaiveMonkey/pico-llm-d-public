"""Single-host smoke checks; not a benchmark or a proof of cache layout."""
import argparse
import json
import math
import time
import uuid
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families


def samples(text, name):
    return {tuple(sorted(s.labels.items())): float(s.value)
            for f in text_string_to_metric_families(text) for s in f.samples
            if s.name == name}


def delta(before, after, name):
    a, b = samples(before, name), samples(after, name)
    if not b or not a.keys() <= b.keys():
        return None
    if any(not math.isfinite(v) or v < 0 for v in (*a.values(), *b.values())):
        return None
    if any(b[k] < v for k, v in a.items()):
        return None
    return sum(b.values()) - sum(a.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['colocated', 'pd'])
    p.add_argument('--model', required=True)
    p.add_argument('--ports', nargs=4, type=int, required=True)
    p.add_argument('--block-size', type=int, required=True)
    p.add_argument('--max-model-len', type=int, required=True)
    args = p.parse_args()
    render, w0, w1, gateway = [f'http://127.0.0.1:{x}' for x in args.ports]
    out = Path('artifacts/nvidia') / (
            time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + args.mode + '-' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    print(f'Artifacts: {out}', flush=True)
    results = []

    def check(name, ok, detail=''):
        results.append({'check': name, 'status': 'PASS' if ok else 'FAIL', 'detail': detail})
        print(f'{results[-1]["status"]}: {name} {detail}', flush=True)

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + '\n')

    with httpx.Client(timeout=180, trust_env=False) as client:
        def get(base, path):
            r = client.get(base + path);
            r.raise_for_status();
            return r

        def post(base, path, body, name):
            r = client.post(base + path, json=body)
            (out / (name + '.json')).write_text(r.text)
            r.raise_for_status();
            return r.json()

        def scrape(base, name):
            text = get(base, '/metrics').text
            (out / (name + '.prom')).write_text(text)
            return text

        def completion(base, body, name):
            data = post(base, '/v1/chat/completions', body, name)
            choices = data.get('choices', [])
            if not choices or not choices[0].get('finish_reason') or not isinstance(choices[0].get('message'), dict):
                raise ValueError(f'Invalid completion: {name}')
            if data.get('usage', {}).get('completion_tokens', 0) <= 0:
                raise ValueError(f'No generated tokens: {name}')
            return data

        def observe(base, before, names, label):
            deadline = time.monotonic() + 20
            while True:
                after = scrape(base, label + '-after')
                values = {n: delta(before, after, n) for n in names}
                if all(v is not None and v > 0 for v in values.values()) or time.monotonic() >= deadline:
                    check(label, all(v is not None and v > 0 for v in values.values()), str(values))
                    return
                time.sleep(1)

        try:
            for name, base in [('render', render), ('worker-0', w0), ('worker-1', w1), ('gateway', gateway)]:
                get(base, '/health');
                check(name + ' health', True)
            for name, base in [('worker-0', w0), ('worker-1', w1)]:
                models = get(base, '/v1/models').json();
                save(name + '-models.json', models)
                check(name + ' model', args.model in [m.get('id') for m in models.get('data', [])])
                text = scrape(base, name + '-initial')
                from pico_llm_d.data_layer.metrics_parser import MetricsParser
                MetricsParser().parse(text);
                check(name + ' gateway-compatible metrics', True)
            scrape(gateway, 'gateway-initial')
            # Unique prefix per run, long enough for multiple full blocks.
            prompt = uuid.uuid4().hex + '\n' + 'The following is synthetic context for a cache test. ' * max(64,
                                                                                                             args.block_size * 2)
            body = {'model': args.model, 'messages': [{'role': 'user', 'content': prompt + '\nReply with OK.'}],
                    'max_tokens': 16, 'temperature': 0, 'stream': False}
            rendered = post(render, '/v1/chat/completions/render', body, 'render')
            ids = rendered.get('token_ids')
            if not isinstance(ids, list) or not all(type(t) is int and t >= 0 for t in ids) or len(
                    ids) < args.block_size * 2 or len(ids) + 16 > args.max_model_len:
                raise ValueError('Invalid render token IDs or prompt length')
            check('render token IDs', True, str(len(ids)))
            if args.mode == 'colocated':
                for i, base in enumerate((w0, w1)):
                    first = completion(base, body, f'worker-{i}-cold')
                    check(f'worker-{i} render token count', first.get('usage', {}).get('prompt_tokens') == len(ids))
                    before = scrape(base, f'worker-{i}-warm-before')
                    completion(base, body, f'worker-{i}-warm')
                    observe(base, before, ['vllm:prefix_cache_hits_total'], f'worker-{i}-warm')
            else:
                before = scrape(w1, 'nixl-before')
            data = completion(gateway, body, 'gateway-completion')
            check('gateway completion', True)
            check('gateway render token count', data.get('usage', {}).get('prompt_tokens') == len(ids))
            if args.mode == 'pd':
                observe(w1, before, ['vllm:nixl_bytes_transferred_sum', 'vllm:nixl_xfer_time_seconds_count'], 'nixl')
            stream_body = dict(body, stream=True)
            done = False;
            chunks = 0
            with client.stream('POST', gateway + '/v1/chat/completions', json=stream_body) as response:
                response.raise_for_status()
                with (out / 'gateway-stream.sse').open('w') as f:
                    for line in response.iter_lines():
                        f.write(line + '\n')
                        if line == 'data: [DONE]':
                            done = True;
                            break
                        if line.startswith('data: '):
                            event = json.loads(line[6:])
                            if 'error' in event: raise ValueError('SSE error')
                            chunks += bool(event.get('choices'))
            check('gateway stream', done and chunks > 0)
            scrape(gateway, 'gateway-final')
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            check('runtime execution', False, str(exc))
        finally:
            save('results.json', results)
    return 0 if results and all(r['status'] == 'PASS' for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
