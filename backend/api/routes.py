"""
PromptForge — FastAPI Route Handlers
Three endpoints covering the full evaluation pipeline.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Body
from fastapi.responses import JSONResponse

from backend.engine.openrouter_client import evaluate
from backend.engine.judge import run_judge
from backend.models.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    JudgeResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------

@router.get("/health", tags=["System"])
async def health_check() -> dict:
    """Liveness probe — confirms the API is up and the config loaded correctly."""
    from config import settings
    return {
        "status": "ok",
        "judge_model": settings.judge_model,
        "openrouter_base_url": settings.openrouter_base_url,
    }


# ---------------------------------------------------------------------------
# Evaluate — concurrent model calls
# ---------------------------------------------------------------------------

@router.post(
    "/evaluate",
    response_model=EvaluationResponse,
    tags=["Evaluation"],
    summary="Run concurrent prompt evaluation across multiple models",
    description=(
        "Dispatches the prompt to all specified models concurrently using asyncio.gather. "
        "Returns per-model response text, latency (ms), token usage, and estimated cost."
    ),
)
async def run_evaluation(
    request: Annotated[EvaluationRequest, Body(...)],
) -> EvaluationResponse:
    logger.info(
        "POST /evaluate | %d model(s) | prompt: %.60s...",
        len(request.models),
        request.prompt,
    )
    try:
        return await evaluate(request)
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Judge — grade an existing evaluation result
# ---------------------------------------------------------------------------

@router.post(
    "/judge",
    response_model=JudgeResponse,
    tags=["Evaluation"],
    summary="Grade evaluation results with LLM-as-a-Judge",
    description=(
        "Accepts the full EvaluationResponse payload and sends each model's response "
        "to the configured judge model for independent scoring. Returns scores, "
        "reasoning, and the winning model."
    ),
)
async def run_judge_endpoint(
    evaluation: Annotated[EvaluationResponse, Body(...)],
) -> JudgeResponse:
    logger.info(
        "POST /judge | grading %d result(s)",
        len(evaluation.results),
    )
    try:
        return await run_judge(evaluation)
    except Exception as exc:
        logger.exception("Judge failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Evaluate + Judge — convenience pipeline endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/evaluate-and-judge",
    tags=["Evaluation"],
    summary="Full pipeline: evaluate then immediately grade results",
    description=(
        "Combines /evaluate and /judge into a single call. "
        "Useful for the Streamlit dashboard one-click workflow."
    ),
)
async def evaluate_and_judge(
    request: Annotated[EvaluationRequest, Body(...)],
) -> dict:
    logger.info(
        "POST /evaluate-and-judge | %d model(s)",
        len(request.models),
    )
    try:
        evaluation: EvaluationResponse = await evaluate(request)
        judgment: JudgeResponse = await run_judge(evaluation)
        return {
            "evaluation": evaluation.model_dump(),
            "judgment": judgment.model_dump(),
        }
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
