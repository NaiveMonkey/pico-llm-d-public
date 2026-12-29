import hashlib
import httpx
from .models import WorkloadSpec, BenchmarkRequest


class PromptGenerator:
    def __init__(self, client: httpx.AsyncClient, render_url: str, model: str, seed: int):
        self.client, self.render_url, self.model, self.seed = client, render_url.rstrip('/'), model, seed

    async def tokens(self, prompt: str) -> list[int]:
        response = await self.client.post(
            self.render_url + '/v1/chat/completions/render',
            json={
                'model': self.model,
                'messages': [
                    {'role': 'user', 'content': prompt}
                ],
                'chat_template_kwargs': {
                    'enable_thinking': False}
            }
        )
        response.raise_for_status()
        return response.json()['token_ids']

    async def generate(self, spec: WorkloadSpec, index: int) -> BenchmarkRequest:
        request_id = f'{self.seed}-{index}'
        unique = hashlib.sha256(request_id.encode()).hexdigest()
        prefix = ''
        if spec.prefix_group:
            group = hashlib.sha256(f'{self.seed}:{spec.prefix_group}'.encode()).hexdigest()
            # Approximate shared content length; actual common blocks measured separately.
            prefix = f'Group {group}. ' + 'Reference context. ' * max(0, (spec.shared_prefix_tokens - 32) // 3)
        base = prefix + f' Request {unique}. Continue writing a detailed explanation. '
        lo, hi = 0, spec.input_tokens * 2
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            prompt = base + ' information' * mid
            n = len(await self.tokens(prompt))
            if n <= spec.input_tokens:
                best = (prompt, n)
                lo = mid + 1
            else:
                hi = mid - 1
        if best is None or spec.input_tokens - best[1] > 4:
            raise ValueError(
                f'Cannot fit target {spec.input_tokens}: {spec.name}, best={None if best is None else best[1]}')
        return BenchmarkRequest(request_id, spec.name, best[0], best[1], spec.output_tokens, f'tenant-{index % 2}',
                                spec.priority)
