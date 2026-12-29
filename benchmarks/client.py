import json
import time
import httpx
from .models import BenchmarkRequest, BenchmarkResult


async def send(client: httpx.AsyncClient, url: str, model: str, req: BenchmarkRequest) -> BenchmarkResult:
    result = BenchmarkResult(req.request_id, req.workload_name, req.output_tokens, req.input_tokens, chunk_gaps=[])
    start = time.perf_counter()
    first = last = None
    done = False
    try:
        async with client.stream(
                'POST',
                url.rstrip('/') + '/v1/chat/completions',
                headers={
                    'X-Tenant-ID': req.tenant_id, 'X-Priority': str(req.priority)
                },
                json={
                    'model': model,
                    'messages': [
                        {'role': 'user', 'content': req.prompt}
                    ],
                    'max_tokens': req.output_tokens,
                    'ignore_eos': True,
                    'temperature': 0,
                    'chat_template_kwargs': {'enable_thinking': False},
                    'stream': True,
                    'stream_options': {'include_usage': True}
                }
        ) as response:
            result.status = response.status_code
            if not response.is_success:
                result.error = (await response.aread()).decode(errors='replace')[:500]
                return result
            async for line in response.aiter_lines():
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    done = True
                    break
                event = json.loads(data)
                if event.get('error'):
                    raise ValueError(str(event['error']))
                usage = event.get('usage')
                if usage:
                    result.completion_tokens = usage.get('completion_tokens')
                    result.prompt_tokens = usage.get('prompt_tokens')
                    result.cached_tokens = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
                if any(c.get('delta', {}).get('content') for c in event.get('choices', [])):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                        result.ttft = now - start
                    if last is not None:
                        result.chunk_gaps.append(now - last)
                    last = now
            if not done:
                result.error = 'SSE ended without [DONE]'
            elif first is not None and result.completion_tokens and result.completion_tokens > 1:
                result.tpot = (last - first) / (result.completion_tokens - 1)
    except (httpx.HTTPError, ValueError) as exc:
        result.error = f'{type(exc).__name__}: {exc}'
    finally:
        result.latency = time.perf_counter() - start
    return result
