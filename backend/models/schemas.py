"""
PromptForge — Pydantic Schemas
Strict data contracts for all request/response payloads across the application.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class ModelTarget(BaseModel):
    """Defines a single model to be evaluated in a concurrent run."""

    model_id: str = Field(
        ...,
        description="OpenRouter model identifier, e.g. 'openai/gpt-4o'.",
        examples=["openai/gpt-4o", "anthropic/claude-3-5-sonnet", "meta-llama/llama-3-70b-instruct"],
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. Higher = more creative, lower = more deterministic.",
    )
    max_tokens: int = Field(
        default=1024,
        ge=1,
        le=32768,
        description="Maximum number of completion tokens to generate.",
    )


class EvaluationRequest(BaseModel):
    """Top-level request payload for a full concurrent evaluation run."""

    prompt: str = Field(
        ...,
        min_length=1,
        description="The user prompt to be sent to all target models.",
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional system-level instruction injected before the user prompt.",
    )
    models: list[ModelTarget] = Field(
        ...,
        min_length=1,
        description="List of models to evaluate concurrently. Minimum 1 required.",
    )


# ---------------------------------------------------------------------------
# Result Schemas
# ---------------------------------------------------------------------------

class TokenUsage(BaseModel):
    """Granular token breakdown returned by the OpenRouter API."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class SingleModelResult(BaseModel):
    """Evaluation result for a single model call."""

    model_id: str
    response_text: str = Field(default="")
    latency_ms: float = Field(
        description="Total round-trip time from request dispatch to response receipt, in milliseconds."
    )
    token_usage: TokenUsage
    estimated_cost_usd: float = Field(
        description="Estimated cost in USD based on a built-in price map."
    )
    error: Optional[str] = Field(
        default=None,
        description="Set if the API call failed; contains the error message.",
    )

    @property
    def success(self) -> bool:
        return self.error is None


class EvaluationResponse(BaseModel):
    """Full response returned after a concurrent evaluation run."""

    prompt: str
    results: list[SingleModelResult]
    total_duration_ms: float = Field(
        description="Wall-clock time for the entire concurrent batch, in milliseconds."
    )

    @property
    def successful_results(self) -> list[SingleModelResult]:
        return [r for r in self.results if r.success]

    @property
    def failed_results(self) -> list[SingleModelResult]:
        return [r for r in self.results if not r.success]


# ---------------------------------------------------------------------------
# Judge Schemas (used in Step 3)
# ---------------------------------------------------------------------------

class JudgeScore(BaseModel):
    """Score assigned by LLM-as-a-Judge for a single model response."""

    model_id: str
    score: float = Field(ge=0)
    max_score: float = Field(ge=1)
    reasoning: str = Field(description="Judge's textual justification for the score.")
    normalized_score: float = Field(
        description="Score normalized to 0.0–1.0 range for easy comparison."
    )


class JudgeResponse(BaseModel):
    """Complete judge evaluation result for an entire evaluation run."""

    prompt: str
    judge_model: str
    scores: list[JudgeScore]
    winner: Optional[str] = Field(
        default=None,
        description="model_id of the highest-scoring model.",
    )
