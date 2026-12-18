# Multi-Provider Async AI Gateway

A resilient, asynchronous Python gateway designed to route LLM requests across multiple providers (OpenAI, Anthropic, and Google Gemini) with streaming support, strict schema validation, and automatic fallback mechanisms.

## Tech Stack

- **Python 3.12** with strict type hints
- **uv** for fast dependency management and deterministic lockfiles
- **HTTPX** for asynchronous connection pooling
- **Pydantic v2** for structured data contracts and configuration validation

## Prerequisites

- [uv](https://docs.astral.sh/uv/) installed on your system

## Setup & Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/ai-gateway.git
   cd ai-gateway

## Project Structure & Async Labs

- `src/ai_gateway/config.py` — Pydantic v2 gateway configuration
- `src/ai_gateway/async_lab.py` — Sequential vs. concurrent event loop benchmark
- `src/ai_gateway/concurrency_lab.py` — Concurrent fan-out with `asyncio.gather` and `asyncio.TaskGroup`
- `src/ai_gateway/providers/base.py` — Abstract LLM provider contract & schemas
- `src/ai_gateway/providers/mock.py` — Simulated async provider with optional failure injection for zero-cost testing

Run the concurrency labs:

```bash
uv run python -m ai_gateway.async_lab
uv run python -m ai_gateway.concurrency_lab
```

## Code Quality & Static Analysis

This repository enforces strict static typing and automated code formatting to ensure production reliability:

- **Ruff** for fast linting, import sorting, and code formatting
- **MyPy (`--strict`)** for static type checking across all source modules

Run quality checks locally before committing:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```
