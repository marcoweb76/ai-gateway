import asyncio
from collections.abc import AsyncIterator

from ai_gateway.providers.base import BaseLLMProvider, LLMRequest, LLMResponse


class MockLLMProvider(BaseLLMProvider):
    """Simulated async provider to demonstrate event loop and coroutines."""

    def __init__(self, name: str = "mock-llm", latency_seconds: float = 1.5) -> None:
        self._name = name
        self._latency = latency_seconds

    @property
    def provider_name(self) -> str:
        return self._name

    async def generate(self, request: LLMRequest) -> LLMResponse:
        print(f"[{self._name}] Sending prompt: '{request.prompt[:25]}...'")
        # Simulates non-blocking network I/O (yields control back to the event loop)
        await asyncio.sleep(self._latency)
        print(f"[{self._name}] Response received after {self._latency}s")

        return LLMResponse(
            content=f"Simulated answer to: {request.prompt}",
            provider=self._name,
            model=request.model,
            input_tokens=len(request.prompt.split()),
            output_tokens=6,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[str]:
        tokens = ["Simulated", " ", "streaming", " ", "response."]
        for token in tokens:
            await asyncio.sleep(0.2)
            yield token
