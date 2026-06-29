"""
PromptForge — Asynchronous OpenRouter Client
Core evaluation engine. Fires concurrent API calls via asyncio.gather,
measures per-call latency, extracts token usage, and estimates cost.
"""

import asyncio
import time
import logging
from typing import Optional

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from config import settings
from backend.models.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    ModelTarget,
    SingleModelResult,
    TokenUsage,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Price map — cost per 1 Million tokens (USD)
# Source: https://openrouter.ai/models — update as pricing changes.
# ---------------------------------------------------------------------------
_PRICE_MAP: dict[str, dict[str, float]] = {
    "openai/gpt-4o":                         {"prompt": 2.50,  "completion": 10.00},
    "openai/gpt-4o-mini":                    {"prompt": 0.15,  "completion": 0.60},
    "openai/o1-mini":                        {"prompt": 3.00,  "completion": 12.00},
    "anthropic/claude-3-5-sonnet":           {"prompt": 3.00,  "completion": 15.00},
    "anthropic/claude-3-haiku":              {"prompt": 0.25,  "completion": 1.25},
    "meta-llama/llama-3-70b-instruct":       {"prompt": 0.59,  "completion": 0.79},
    "meta-llama/llama-3-8b-instruct":        {"prompt": 0.07,  "completion": 0.07},
    "mistralai/mistral-7b-instruct":         {"prompt": 0.07,  "completion": 0.07},
    "mistralai/mixtral-8x7b-instruct":       {"prompt": 0.24,  "completion": 0.24},
    "google/gemini-flash-1.5":               {"prompt": 0.075, "completion": 0.30},
    "google/gemini-pro-1.5":                 {"prompt": 1.25,  "completion": 5.00},
}

_FALLBACK_PRICE = {"prompt": 1.00, "completion": 3.00}


def _estimate_cost(model_id: str, usage: TokenUsage) -> float:
    """Calculate estimated USD cost from token usage and the built-in price map."""
    prices = _PRICE_MAP.get(model_id, _FALLBACK_PRICE)
    cost = (
        usage.prompt_tokens     / 1_000_000 * prices["prompt"]
        + usage.completion_tokens / 1_000_000 * prices["completion"]
    )
    return round(cost, 8)


def _build_messages(request: EvaluationRequest) -> list[dict]:
    """Construct the OpenAI-compatible messages array from the evaluation request."""
    messages = []
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt})
    messages.append({"role": "user", "content": request.prompt})
    return messages


def _parse_token_usage(data: dict) -> TokenUsage:
    """Safely extract token counts from the API response body."""
    usage = data.get("usage", {})
    return TokenUsage(
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        total_tokens=usage.get("total_tokens", 0),
    )


# ---------------------------------------------------------------------------
# Core Client Class
# ---------------------------------------------------------------------------

class OpenRouterClient:
    """
    Manages a shared httpx.AsyncClient session for the lifetime of the engine.
    Use as an async context manager to ensure the connection pool is released.
    """

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "OpenRouterClient":
        self._client = httpx.AsyncClient(
            base_url=settings.openrouter_base_url,
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/promptforge",
                "X-Title": "PromptForge",
            },
            timeout=httpx.Timeout(settings.request_timeout),
        )
        return self

    async def __aexit__(self, *_) -> None:
        if self._client:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Single Model Call — with retry logic and latency measurement
    # ------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _call_model_raw(
        self,
        model: ModelTarget,
        messages: list[dict],
    ) -> tuple[dict, float]:
        """
        Makes a single chat completion request to OpenRouter.
        Returns the raw response dict and the measured latency in milliseconds.
        Retries up to 3 times on transient network/timeout errors.
        """
        payload = {
            "model": model.model_id,
            "messages": messages,
            "temperature": model.temperature,
            "max_tokens": model.max_tokens,
        }

        t_start = time.perf_counter()
        response = await self._client.post("/chat/completions", json=payload)
        latency_ms = (time.perf_counter() - t_start) * 1000

        response.raise_for_status()
        return response.json(), latency_ms

    async def call_model(
        self,
        model: ModelTarget,
        request: EvaluationRequest,
    ) -> SingleModelResult:
        """
        Evaluates one model and returns a fully-populated SingleModelResult.
        Catches all exceptions so a single model failure never aborts the batch.
        """
        messages = _build_messages(request)
        logger.info("Dispatching request → %s", model.model_id)

        try:
            data, latency_ms = await self._call_model_raw(model, messages)

            choices = data.get("choices", [])
            response_text = (
                choices[0].get("message", {}).get("content", "")
                if choices
                else ""
            )

            token_usage = _parse_token_usage(data)
            estimated_cost = _estimate_cost(model.model_id, token_usage)

            logger.info(
                "✓ %s | %.0f ms | %d tokens | $%.6f",
                model.model_id,
                latency_ms,
                token_usage.total_tokens,
                estimated_cost,
            )

            return SingleModelResult(
                model_id=model.model_id,
                response_text=response_text,
                latency_ms=round(latency_ms, 2),
                token_usage=token_usage,
                estimated_cost_usd=estimated_cost,
            )

        except httpx.HTTPStatusError as exc:
            error_msg = f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
            logger.error("✗ %s | %s", model.model_id, error_msg)
            return SingleModelResult(
                model_id=model.model_id,
                latency_ms=0.0,
                token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                estimated_cost_usd=0.0,
                error=error_msg,
            )

        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {str(exc)}"
            logger.error("✗ %s | %s", model.model_id, error_msg)
            return SingleModelResult(
                model_id=model.model_id,
                latency_ms=0.0,
                token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                estimated_cost_usd=0.0,
                error=error_msg,
            )

    # ------------------------------------------------------------------
    # Concurrent Evaluation — the heart of PromptForge
    # ------------------------------------------------------------------

    async def run_concurrent_evaluation(
        self,
        request: EvaluationRequest,
    ) -> EvaluationResponse:
        """
        Fires all model calls concurrently using asyncio.gather.
        Wall-clock time is approximately equal to the slowest single call,
        not the sum of all calls — that is the entire value proposition.
        """
        logger.info(
            "Starting concurrent evaluation: %d model(s) | prompt: %.60s...",
            len(request.models),
            request.prompt,
        )

        t_batch_start = time.perf_counter()

        # All coroutines dispatched simultaneously — no sequential waiting.
        results: list[SingleModelResult] = await asyncio.gather(
            *[self.call_model(model, request) for model in request.models]
        )

        total_duration_ms = (time.perf_counter() - t_batch_start) * 1000

        successful = sum(1 for r in results if r.error is None)
        logger.info(
            "Batch complete | %.0f ms total | %d/%d successful",
            total_duration_ms,
            successful,
            len(results),
        )

        return EvaluationResponse(
            prompt=request.prompt,
            results=results,
            total_duration_ms=round(total_duration_ms, 2),
        )


# ---------------------------------------------------------------------------
# Convenience Function — for use outside async context managers
# ---------------------------------------------------------------------------

async def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    """
    Top-level entry point. Creates a client session, runs the evaluation,
    and guarantees the HTTP connection pool is closed afterwards.
    """
    async with OpenRouterClient() as client:
        return await client.run_concurrent_evaluation(request)
