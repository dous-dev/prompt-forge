"""
PromptForge — Central Configuration
Loads all settings from environment variables via pydantic-settings.
A single `settings` instance is imported throughout the entire project.
"""

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- OpenRouter ---
    openrouter_api_key: str = Field(..., description="Secret API key for OpenRouter.")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        description="Base URL for the OpenRouter REST API.",
    )

    # --- Judge ---
    judge_model: str = Field(
        default="openai/gpt-4o",
        description="Model identifier used by the LLM-as-a-Judge grader.",
    )
    judge_max_score: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Upper bound of the judge's numeric scoring scale.",
    )

    # --- FastAPI Server ---
    fastapi_host: str = Field(default="127.0.0.1")
    fastapi_port: int = Field(default=8000, ge=1024, le=65535)

    # --- Streamlit ---
    streamlit_port: int = Field(default=8501, ge=1024, le=65535)

    # --- HTTP Client ---
    request_timeout: float = Field(
        default=60.0,
        gt=0,
        description="Per-request timeout in seconds for the async HTTP client.",
    )

    @field_validator("openrouter_api_key")
    @classmethod
    def api_key_must_not_be_placeholder(cls, v: str) -> str:
        if v.startswith("your_") or v == "":
            raise ValueError(
                "OPENROUTER_API_KEY is not set. "
                "Copy .env.example to .env and fill in your real key."
            )
        return v


# Single application-wide instance — import this everywhere.
settings = Settings()
