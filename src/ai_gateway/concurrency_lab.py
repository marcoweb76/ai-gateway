import asyncio
import time

from ai_gateway.providers.base import LLMRequest, LLMResponse
from ai_gateway.providers.mock import MockLLMProvider


async def fan_out_with_gather(prompt: str) -> list[LLMResponse]:
    """Dispatch the same prompt concurrently across multiple providers using asyncio.gather.

    Args:
        prompt: The user input text to be evaluated by all providers.

    Returns:
        A list of LLMResponse objects ordered identically to the input providers.
    """
    providers = [
        MockLLMProvider(name="openai-sim", latency_seconds=1.2),
        MockLLMProvider(name="anthropic-sim", latency_seconds=1.8),
        MockLLMProvider(name="gemini-sim", latency_seconds=0.9),
    ]

    start = time.perf_counter()
    coroutines = [
        provider.generate(LLMRequest(prompt=prompt, model="default-model"))
        for provider in providers
    ]
    results = await asyncio.gather(*coroutines)
    elapsed = time.perf_counter() - start

    print(f"[gather] Completed {len(results)} providers in {elapsed:.2f}s")
    return results


async def resilient_gather(prompt: str) -> None:
    """Execute concurrent provider calls while isolating individual failures.

    Uses `return_exceptions=True` so a single failing provider does not abort
    healthy responses from sibling providers.

    Args:
        prompt: The user input text sent to all providers.
    """
    providers = [
        MockLLMProvider(name="openai-sim", latency_seconds=0.8),
        MockLLMProvider(name="anthropic-sim", latency_seconds=0.5, should_fail=True),
        MockLLMProvider(name="gemini-sim", latency_seconds=0.6),
    ]

    outcomes = await asyncio.gather(
        *(
            p.generate(LLMRequest(prompt=prompt, model="default-model"))
            for p in providers
        ),
        return_exceptions=True,
    )

    for provider, outcome in zip(providers, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            print(f"[resilient_gather] {provider.provider_name} error: {outcome}")
        else:
            print(f"[resilient_gather] {provider.provider_name} ok: {outcome.content}")


async def structured_task_group(prompt: str) -> list[LLMResponse]:
    """Run concurrent tasks inside an asyncio.TaskGroup with structured cancellation.

    If any provider task raises an exception, sibling tasks are immediately
    cancelled and errors are surfaced as an ExceptionGroup.

    Args:
        prompt: The user input text to send across providers.

    Returns:
        A list of completed LLMResponse objects when all tasks succeed.
    """
    providers = [
        MockLLMProvider(name="openai-sim", latency_seconds=1.0),
        MockLLMProvider(name="gemini-sim", latency_seconds=0.7),
    ]

    tasks: list[asyncio.Task[LLMResponse]] = []
    start = time.perf_counter()

    async with asyncio.TaskGroup() as tg:
        for provider in providers:
            req = LLMRequest(prompt=prompt, model="default-model")
            tasks.append(tg.create_task(provider.generate(req)))

    elapsed = time.perf_counter() - start
    print(f"[TaskGroup] All {len(tasks)} tasks succeeded in {elapsed:.2f}s")
    return [task.result() for task in tasks]


async def main() -> None:
    print("--- 1. Fan-out with asyncio.gather ---")
    await fan_out_with_gather("Compare RAG and Fine-Tuning")

    print("\n--- 2. Partial Failure Isolation (return_exceptions=True) ---")
    await resilient_gather("Summarize system architecture")

    print("\n--- 3. Structured Concurrency with asyncio.TaskGroup ---")
    try:
        await structured_task_group("Explain structured concurrency")
    except* RuntimeError as exc_group:
        for err in exc_group.exceptions:
            print(f"[TaskGroup] Caught grouped error: {err}")


if __name__ == "__main__":
    asyncio.run(main())
