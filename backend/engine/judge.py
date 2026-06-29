"""
PromptForge — LLM-as-a-Judge Module
Uses a reference model (default: GPT-4o) to grade responses from evaluated models.
Each response is scored independently to eliminate position bias.
All grading calls are dispatched concurrently via asyncio.gather.
"""

import asyncio
import json
import logging
import re
from typing import Optional

import httpx

from config import settings
from backend.models.schemas import (
    EvaluationResponse,
    JudgeResponse,
    JudgeScore,
    SingleModelResult,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Judge Prompt Template
# ---------------------------------------------------------------------------
# Structured JSON output is enforced in the prompt itself.
# The judge evaluates each response in isolation — it never sees other models'
# responses, eliminating order/position bias in scoring.

_JUDGE_SYSTEM_PROMPT = """\
You are an expert AI output evaluator with deep knowledge of factual accuracy, \
logical reasoning, and clear communication. Your sole task is to objectively \
score a single AI-generated response against the original user prompt.

You must respond with ONLY a valid JSON object. No preamble, no explanation \
outside the JSON, no markdown fences. Just the raw JSON.
"""

_JUDGE_USER_TEMPLATE = """\
## Original Prompt
{prompt}

## AI Response Under Evaluation
{response_text}

## Evaluation Criteria
Score the response from 1 to {max_score} based on the following dimensions:

| Dimension       | Weight | Description                                                  |
|-----------------|--------|--------------------------------------------------------------|
| Relevance       | 30%    | Does the response directly and fully address the prompt?     |
| Accuracy        | 40%    | Is the information factually correct, free of hallucinations?|
| Completeness    | 20%    | Is the answer sufficiently thorough and well-developed?      |
| Clarity         | 10%    | Is it well-structured, readable, and concise?               |

## Required JSON Output Format
{{
  "score": <integer from 1 to {max_score}>,
  "reasoning": "<2-4 sentence justification covering the key strengths and weaknesses>"
}}
"""


# ---------------------------------------------------------------------------
# JSON Parsing — robust extraction with fallback regex
# ---------------------------------------------------------------------------

def _extract_json_from_text(text: str) -> Optional[dict]:
    """
    Attempts to parse a JSON object from raw LLM output.
    Handles cases where the model wraps JSON in markdown code fences or
    adds preamble text before the actual JSON object.
    """
    # Attempt 1: direct parse (model returned clean JSON)
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Attempt 2: extract content inside ```json ... ``` fences
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Attempt 3: find the first {...} block in the string
    brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Single Grading Call
# ---------------------------------------------------------------------------

async def _grade_single_result(
    client: httpx.AsyncClient,
    original_prompt: str,
    result: SingleModelResult,
    max_score: int,
) -> JudgeScore:
    """
    Sends one model's response to the judge model for scoring.
    Returns a JudgeScore even on failure (score=0, reasoning describes the error).
    """
    if result.error is not None:
        logger.warning(
            "Skipping judge for %s — model call failed: %s",
            result.model_id,
            result.error,
        )
        return JudgeScore(
            model_id=result.model_id,
            score=0.0,
            max_score=float(max_score),
            reasoning=f"Could not evaluate: the model call failed with error — {result.error}",
            normalized_score=0.0,
        )

    user_content = _JUDGE_USER_TEMPLATE.format(
        prompt=original_prompt,
        response_text=result.response_text,
        max_score=max_score,
    )

    payload = {
        "model": settings.judge_model,
        "messages": [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        "temperature": 0.0,     # deterministic grading — no creative variation
        "max_tokens": 512,
        "response_format": {"type": "json_object"},   # supported by GPT-4o
    }

    try:
        response = await client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()

        raw_text: str = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )

        parsed = _extract_json_from_text(raw_text)

        if parsed is None:
            raise ValueError(f"Could not extract JSON from judge output: {raw_text[:300]}")

        raw_score = float(parsed.get("score", 0))
        # Clamp to valid range in case the model exceeds boundaries
        score = max(0.0, min(float(max_score), raw_score))
        reasoning = str(parsed.get("reasoning", "No reasoning provided."))
        normalized = round(score / max_score, 4)

        logger.info(
            "Judge scored %s → %.1f/%d (%.0f%%) | %s",
            result.model_id,
            score,
            max_score,
            normalized * 100,
            reasoning[:80],
        )

        return JudgeScore(
            model_id=result.model_id,
            score=score,
            max_score=float(max_score),
            reasoning=reasoning,
            normalized_score=normalized,
        )

    except httpx.HTTPStatusError as exc:
        error_msg = f"Judge HTTP error {exc.response.status_code}: {exc.response.text[:200]}"
        logger.error("Judge failed for %s: %s", result.model_id, error_msg)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)}"
        logger.error("Judge failed for %s: %s", result.model_id, error_msg)

    return JudgeScore(
        model_id=result.model_id,
        score=0.0,
        max_score=float(max_score),
        reasoning=f"Evaluation failed: {error_msg}",
        normalized_score=0.0,
    )


# ---------------------------------------------------------------------------
# Main Judge Entry Point
# ---------------------------------------------------------------------------

async def run_judge(evaluation: EvaluationResponse) -> JudgeResponse:
    """
    Grades all model results from a completed evaluation run.
    All grading calls are dispatched concurrently — same async pattern
    as the evaluation engine itself.

    Only models that returned successful responses are graded;
    failed models automatically receive a score of 0.
    """
    max_score = settings.judge_max_score

    logger.info(
        "Judge starting | model=%s | grading %d result(s)",
        settings.judge_model,
        len(evaluation.results),
    )

    async with httpx.AsyncClient(
        base_url=settings.openrouter_base_url,
        headers={
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/promptforge",
            "X-Title": "PromptForge-Judge",
        },
        timeout=httpx.Timeout(settings.request_timeout),
    ) as client:
        scores: list[JudgeScore] = await asyncio.gather(
            *[
                _grade_single_result(client, evaluation.prompt, result, max_score)
                for result in evaluation.results
            ]
        )

    winner: Optional[str] = None
    successful_scores = [s for s in scores if s.score > 0]
    if successful_scores:
        best = max(successful_scores, key=lambda s: s.normalized_score)
        winner = best.model_id
        logger.info("Winner: %s (score=%.1f/%d)", winner, best.score, max_score)

    return JudgeResponse(
        prompt=evaluation.prompt,
        judge_model=settings.judge_model,
        scores=scores,
        winner=winner,
    )
