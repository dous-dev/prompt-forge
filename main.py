"""
PromptForge — Application Entrypoint
Run with: python main.py
Or:        uvicorn main:app --reload
"""

import uvicorn
from backend.api.app import app  # noqa: F401 — re-exported for uvicorn
from config import settings

if __name__ == "__main__":
    uvicorn.run(
        "backend.api.app:app",
        host=settings.fastapi_host,
        port=settings.fastapi_port,
        reload=True,
        log_level="info",
    )
