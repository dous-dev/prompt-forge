"""
PromptForge — Judge Module Tests
Tests for JSON parsing robustness, score normalization, and winner detection.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from backend.engine.judge import _extract_json_from_text, run_judge
from backend.models.schemas import (
    EvaluationResponse,
    JudgeResponse,
    SingleModelResult,
    TokenUsage,
)


# ---------------------------------------------------------------------------
# Unit Tests — JSON parser robustness
# ---------------------------------------------------------------------------

class TestJsonExtraction:
    def test_clean_json(self):
        raw = '{"score": 8, "reasoning": "Excellent response."}'
        result = _extract_json_from_text(raw)
        assert result == {"score": 8, "reasoning": "Excellent response."}

    def test_json_with_markdown_fence(self):
        raw = '```json\n{"score": 7, "reasoning": "Good but incomplete."}\n```'
        result = _extract_json_from_text(raw)
        assert result is not None
        assert result["score"] == 7

    def test_json_with_preamble_text(self):
        raw = 'Sure, here is my evaluation:\n{"score": 5, "reasoning": "Average."}'
        result = _extract_json_from_text(raw)
        assert result is not None
        assert result["score"] == 5

    def test_completely_invalid_text_returns_none(self):
        raw = "I cannot evaluate this response."
        result = _extract_json_from_text(raw)
        assert result is None

    def test_json_fence_without_language_tag(self):
        raw = '```\n{"score": 9, "reasoning": "Outstanding."}\n```'
        result = _extract_json_from_text(raw)
        assert result is not None
        assert result["score"] == 9


# ---------------------------------------------------------------------------
# Unit Tests — Score clamping and normalization
# ---------------------------------------------------------------------------

class TestScoreNormalization:
    def _make_eval_response(self, response_text: str, model_id: str = "openai/gpt-4o-mini") -> EvaluationResponse:
        return EvaluationResponse(
            prompt="What is 2+2?",
            results=[
                SingleModelResult(
                    model_id=model_id,
                    response_text=response_text,
                    latency_ms=200.0,
                    token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    estimated_cost_usd=0.00001,
                )
            ],
            total_duration_ms=200.0,
        )

    @pytest.mark.asyncio
    async def test_successful_grading(self):
        fake_judge_reply = {
            "choices": [{"message": {"content": '{"score": 8, "reasoning": "Good answer."}'}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
        }
        mock_response = MagicMock()
        mock_response.json.return_value = fake_judge_reply
        mock_response.raise_for_status = MagicMock()

        eval_response = self._make_eval_response("The answer is 4.")

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_response
            judge_result: JudgeResponse = await run_judge(eval_response)

        assert len(judge_result.scores) == 1
        assert judge_result.scores[0].score == 8.0
        assert judge_result.scores[0].normalized_score == 0.8
        assert judge_result.winner == "openai/gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_failed_model_gets_zero(self):
        eval_response = EvaluationResponse(
            prompt="What is 2+2?",
            results=[
                SingleModelResult(
                    model_id="broken/model",
                    latency_ms=0.0,
                    token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                    estimated_cost_usd=0.0,
                    error="HTTP 500: Internal Server Error",
                )
            ],
            total_duration_ms=0.0,
        )

        judge_result = await run_judge(eval_response)

        assert judge_result.scores[0].score == 0.0
        assert judge_result.scores[0].normalized_score == 0.0
        assert judge_result.winner is None

    @pytest.mark.asyncio
    async def test_winner_is_highest_scorer(self):
        fake_responses = [
            '{"score": 6, "reasoning": "Decent."}',
            '{"score": 9, "reasoning": "Excellent."}',
            '{"score": 4, "reasoning": "Poor."}',
        ]
        model_ids = [
            "openai/gpt-4o-mini",
            "anthropic/claude-3-haiku",
            "meta-llama/llama-3-8b-instruct",
        ]

        call_count = 0

        async def fake_post(*args, **kwargs):
            nonlocal call_count
            mock_resp = MagicMock()
            mock_resp.raise_for_status = MagicMock()
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": fake_responses[call_count]}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
            }
            call_count += 1
            return mock_resp

        eval_response = EvaluationResponse(
            prompt="Explain quantum entanglement.",
            results=[
                SingleModelResult(
                    model_id=mid,
                    response_text=f"Response from {mid}",
                    latency_ms=100.0,
                    token_usage=TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
                    estimated_cost_usd=0.00005,
                )
                for mid in model_ids
            ],
            total_duration_ms=100.0,
        )

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock, side_effect=fake_post):
            judge_result = await run_judge(eval_response)

        assert judge_result.winner == "anthropic/claude-3-haiku"
        scores_by_model = {s.model_id: s.score for s in judge_result.scores}
        assert scores_by_model["anthropic/claude-3-haiku"] == 9.0
