import asyncio
import time

from ai_gateway.providers.base import LLMRequest
from ai_gateway.providers.mock import MockLLMProvider


async def run_sequential() -> None:
    provider = MockLLMProvider(name="gemini-sim", latency_seconds=1.5)
    req1 = LLMRequest(prompt="Explain event loops in Python", model="gemini-2.5-flash")
    req2 = LLMRequest(prompt="Explain coroutines and await", model="gemini-2.5-flash")

    start = time.perf_counter()
    # Awaiting one by one blocks the current coroutine flow sequentially
    await provider.generate(req1)
    await provider.generate(req2)
    elapsed = time.perf_counter() - start
    print(f"Sequential total time: {elapsed:.2f}s\n")


async def run_with_tasks() -> None:
    provider = MockLLMProvider(name="gemini-sim", latency_seconds=1.5)
    req1 = LLMRequest(prompt="Explain event loops in Python", model="gemini-2.5-flash")
    req2 = LLMRequest(prompt="Explain coroutines and await", model="gemini-2.5-flash")

    start = time.perf_counter()
    # Scheduling coroutines as Tasks on the event loop allows overlapping I/O wait
    task1 = asyncio.create_task(provider.generate(req1))
    task2 = asyncio.create_task(provider.generate(req2))

    res1 = await task1
    res2 = await task2
    elapsed = time.perf_counter() - start
    print(f"Concurrent Tasks total time: {elapsed:.2f}s")
    print(f"Results: {res1.provider} & {res2.provider}")


async def main() -> None:
    await run_sequential()
    await run_with_tasks()


if __name__ == "__main__":
    # Creates the event loop, runs main(), and closes the loop cleanly
    asyncio.run(main())
