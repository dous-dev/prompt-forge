"""
PromptForge — FastAPI Application Factory
Creates and configures the FastAPI app instance with CORS, logging, and routes.
"""

import logging
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router

# ---------------------------------------------------------------------------
# Logging — structured, readable output for development and production
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title="PromptForge API",
        description=(
            "Asynchronous LLMOps Evaluation Engine. "
            "Concurrently test prompts across multiple AI models via OpenRouter, "
            "measure performance, and grade outputs with LLM-as-a-Judge."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        contact={
            "name": "PromptForge",
            "url": "https://github.com/promptforge",
        },
        license_info={
            "name": "MIT",
        },
    )

    # Allow Streamlit frontend (and local dev) to call the API
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1")

    @app.on_event("startup")
    async def _startup() -> None:
        logger.info("PromptForge API started — docs at /docs")

    return app


app = create_app()
