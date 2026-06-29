"""
PromptForge — Engine Tests
Tests for the async OpenRouter client, cost estimation, and schema validation.
Run with: pytest tests/ -v
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from backend.models.schemas import (
    EvaluationRequest,
    ModelTarget,
    SingleModelResult,
    TokenUsage,
)
from backend.engine.openrouter_client import _estimate_cost, _build_messages


# ---------------------------------------------------------------------------
# Unit Tests — Pure logic, no network calls
# ---------------------------------------------------------------------------

class TestCostEstimation:
    def test_known_model_cost(self):
        usage = TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
        cost = _estimate_cost("openai/gpt-4o", usage)
        # (1000/1M * 2.50) + (500/1M * 10.00) = 0.0025 + 0.005 = 0.0075
        assert abs(cost - 0.0075) < 1e-6

    def test_unknown_model_uses_fallback(self):
        usage = TokenUsage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)
        cost = _estimate_cost("unknown/model-xyz", usage)
        assert cost > 0

    def test_zero_tokens_zero_cost(self):
        usage = TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        cost = _estimate_cost("openai/gpt-4o", usage)
        assert cost == 0.0


class TestMessageBuilder:
    def test_user_prompt_only(self):
        request = EvaluationRequest(
            prompt="Hello world",
            models=[ModelTarget(model_id="openai/gpt-4o-mini")],
        )
        messages = _build_messages(request)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello world"

    def test_with_system_prompt(self):
        request = EvaluationRequest(
            prompt="Hello world",
            system_prompt="You are a helpful assistant.",
            models=[ModelTarget(model_id="openai/gpt-4o-mini")],
        )
        messages = _build_messages(request)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"


class TestSchemaValidation:
    def test_model_target_defaults(self):
        model = ModelTarget(model_id="openai/gpt-4o")
        assert model.temperature == 0.7
        assert model.max_tokens == 1024

    def test_evaluation_request_requires_models(self):
        with pytest.raises(Exception):
            EvaluationRequest(prompt="test", models=[])

    def test_single_result_success_property(self):
        result = SingleModelResult(
            model_id="openai/gpt-4o",
            response_text="Hello",
            latency_ms=123.4,
            token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            estimated_cost_usd=0.0001,
        )
        assert result.success is True

    def test_single_result_error_property(self):
        result = SingleModelResult(
            model_id="openai/gpt-4o",
            latency_ms=0.0,
            token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            estimated_cost_usd=0.0,
            error="HTTP 429: Rate limit exceeded",
        )
        assert result.success is False


# ---------------------------------------------------------------------------
# Integration Test — Mocked network (no real API key required)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_evaluation_mocked():
    """
    Verifies that asyncio.gather dispatches all model calls and
    aggregates results correctly — without any real network traffic.
    """
    fake_response = {
        "choices": [{"message": {"content": "Mocked response text"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = fake_response
    mock_http_response.raise_for_status = MagicMock()

    request = EvaluationRequest(
        prompt="What is the capital of France?",
        models=[
            ModelTarget(model_id="openai/gpt-4o-mini"),
            ModelTarget(model_id="anthropic/claude-3-haiku"),
            ModelTarget(model_id="meta-llama/llama-3-8b-instruct"),
        ],
    )

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_http_response

        from backend.engine.openrouter_client import evaluate
        response = await evaluate(request)

    assert len(response.results) == 3
    assert all(r.error is None for r in response.results)
    assert all(r.response_text == "Mocked response text" for r in response.results)
    assert response.total_duration_ms > 0
    assert len(response.successful_results) == 3
    assert len(response.failed_results) == 0
