import asyncio
import time
from .client import send


async def run(client, url, model, requests, concurrency):
    semaphore = asyncio.Semaphore(concurrency)

    async def one(req):
        async with semaphore:
            return await send(client, url, model, req)

    start = time.perf_counter()
    results = await asyncio.gather(*(one(req) for req in requests))
    return results, time.perf_counter() - start
