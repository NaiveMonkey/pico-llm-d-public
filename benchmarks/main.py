import argparse
import asyncio
import httpx
from .prompt_generator import PromptGenerator
from .scenarios import specs
from .runner import run
from .reporter import report


async def main(args):
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout),
                                 limits=httpx.Limits(max_connections=args.concurrency,
                                                     max_keepalive_connections=args.concurrency)) as client:
        generator = PromptGenerator(client, args.render_url, args.model, args.seed)
        requests = []
        for i, spec in enumerate(specs(args.scenario, args.count, args.scale)):
            if spec.input_tokens + spec.output_tokens > args.max_model_len:
                raise ValueError('Workload exceeds model context length')
            requests.append(await generator.generate(spec, i))
        print('Prepared', len(requests), 'requests; starting timed run')
        results, elapsed = await run(client, args.url, args.model, requests, args.concurrency)
        report(results, elapsed, vars(args), args.output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scenario', choices=['unique', 'shared', 'mixed', 'overload'])
    p.add_argument('--url', default='http://127.0.0.1:9000')
    p.add_argument('--render-url', default='http://127.0.0.1:8000')
    p.add_argument('--model', default='Qwen/Qwen3-0.6B')
    p.add_argument('--count', type=int, default=6)
    p.add_argument('--concurrency', type=int, default=2)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--scale', type=int, default=1)
    p.add_argument('--max-model-len', type=int, default=2048)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--output', default='results/benchmark.json')
    args = p.parse_args()
    if min(args.count, args.concurrency, args.scale, args.max_model_len) < 1 or args.timeout <= 0:
        p.error('positive values required')
    asyncio.run(main(args))
