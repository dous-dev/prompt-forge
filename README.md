<div align="center">

# ⚡ PromptForge

### Asynchronous LLMOps Evaluation Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-API-6C47FF?style=for-the-badge&logoColor=white)](https://openrouter.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000?style=for-the-badge)](https://github.com/psf/black)

**An advanced LLMOps developer tool for concurrently testing and evaluating prompts across multiple AI models — with automatic LLM-as-a-Judge scoring, latency tracking, and cost analytics.**

[Features](#-features) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Configuration](#-configuration)

</div>

---

## 🎯 What is PromptForge?

PromptForge eliminates the pain of manually testing the same prompt across different LLMs one by one. Instead of waiting 30+ seconds for sequential API calls, it **fires all requests simultaneously** using Python's `asyncio.gather`, collects results in the time it takes the *slowest* model to respond, and automatically grades every response with a reference judge model.

**Built for:** ML Engineers, LLMOps teams, and AI researchers who need to benchmark prompts across GPT-4o, Claude 3.5, Llama 3, Mistral, and Gemini — without switching between tools or writing boilerplate.

---

## ✨ Features

| Feature | Description |
|---|---|
| ⚡ **Async Evaluation Engine** | `asyncio.gather` fires all model calls concurrently — wall-clock time ≈ slowest single call |
| 🧑‍⚖️ **LLM-as-a-Judge** | GPT-4o automatically grades responses on Relevance, Accuracy, Completeness, and Clarity |
| 📊 **Cost & Latency Tracking** | Per-call latency (ms), token usage breakdown, and USD cost estimation from a built-in price map |
| 🔌 **Unified API via OpenRouter** | Switch models by changing a string — no separate SDK integrations |
| 🛡️ **Robust Error Isolation** | One model's failure never aborts the batch — errors are captured per-result |
| 🔁 **Auto-Retry with Backoff** | Transient network/timeout errors trigger exponential backoff (up to 3 attempts) |
| 🎨 **Interactive Dashboard** | Streamlit frontend with Plotly charts for latency, cost, token usage, and judge scores |
| 📐 **Strict Data Validation** | Full Pydantic v2 schema enforcement on all request/response payloads |
| 🔐 **Zero Hardcoded Secrets** | All credentials loaded exclusively from `.env` via `pydantic-settings` |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    PromptForge Architecture                     │
└─────────────────────────────────────────────────────────────────┘

  User Input (Prompt + Models)
          │
          ▼
  ┌───────────────┐     REST API      ┌─────────────────────────┐
  │   Streamlit   │ ──────────────▶  │      FastAPI Backend    │
  │   Dashboard   │ ◀──────────────  │   /api/v1/evaluate      │
  │  (port 8501)  │   JSON Response  │   /api/v1/judge         │
  └───────────────┘                  │   /api/v1/eval+judge    │
                                     └──────────┬──────────────┘
                                                │
                              ┌─────────────────▼─────────────────┐
                              │     Async Evaluation Engine        │
                              │                                    │
                              │   asyncio.gather([               │
                              │     call(gpt-4o-mini),           │
                              │     call(claude-haiku),          │
                              │     call(llama-3-8b),            │
                              │   ])  ← all fired simultaneously  │
                              └─────────────────┬─────────────────┘
                                                │
                              ┌─────────────────▼─────────────────┐
                              │           OpenRouter API           │
                              │   Unified gateway to all models    │
                              │   openai/ · anthropic/ · meta-llama│
                              │   mistralai/ · google/             │
                              └─────────────────┬─────────────────┘
                                                │
                              ┌─────────────────▼─────────────────┐
                              │        LLM-as-a-Judge Module       │
                              │                                    │
                              │   Each response graded in          │
                              │   isolation (no position bias)     │
                              │   Score: 1–10 on 4 dimensions      │
                              └────────────────────────────────────┘
```

### Project Structure

```
prompt_forge/
│
├── main.py                     # Uvicorn entrypoint
├── config.py                   # pydantic-settings central config
├── requirements.txt
├── pytest.ini
├── .env.example                # Safe template — copy to .env
├── .gitignore
│
├── backend/
│   ├── engine/
│   │   ├── openrouter_client.py  # Async engine + httpx client
│   │   └── judge.py              # LLM-as-a-Judge grading module
│   ├── api/
│   │   ├── app.py                # FastAPI app factory + CORS
│   │   └── routes.py             # All endpoint handlers
│   └── models/
│       └── schemas.py            # Pydantic v2 request/response schemas
│
├── frontend/
│   └── app.py                  # Streamlit dashboard
│
└── tests/
    ├── test_engine.py          # Engine + schema unit tests
    └── test_judge.py           # Judge module tests (mocked)
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- An [OpenRouter API key](https://openrouter.ai/keys) (free tier available)

### 1. Clone the repository

```bash
git clone https://github.com/dous-dev/prompt-forge.git
cd prompt-forge
```

### 2. Create and activate virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and set your OpenRouter API key:

```env
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

### 5. Run the backend

```bash
python main.py
```

API is now live at `http://127.0.0.1:8000` · Swagger docs at `http://127.0.0.1:8000/docs`

### 6. Run the Streamlit dashboard (new terminal)

```bash
streamlit run frontend/app.py
```

Dashboard is now live at `http://localhost:8501`

---

## 🧪 Running Tests

All tests use mocked HTTP — **no API key or internet required.**

```bash
pytest tests/ -v
```

Expected output: **11 tests passing**

```
tests/test_engine.py::TestCostEstimation::test_known_model_cost           PASSED
tests/test_engine.py::TestCostEstimation::test_unknown_model_uses_fallback PASSED
tests/test_engine.py::TestCostEstimation::test_zero_tokens_zero_cost       PASSED
tests/test_engine.py::TestMessageBuilder::test_user_prompt_only            PASSED
tests/test_engine.py::TestMessageBuilder::test_with_system_prompt          PASSED
tests/test_engine.py::TestSchemaValidation::test_model_target_defaults     PASSED
tests/test_engine.py::TestSchemaValidation::test_evaluation_request...     PASSED
tests/test_engine.py::TestSchemaValidation::test_single_result_success...  PASSED
tests/test_engine.py::TestSchemaValidation::test_single_result_error...    PASSED
tests/test_engine.py::test_concurrent_evaluation_mocked                    PASSED
tests/test_judge.py::TestJsonExtraction::test_clean_json                   PASSED
...
================================================ 11 passed in X.XXs
```

---

## 🌐 API Reference

### `GET /api/v1/health`
Liveness probe — confirms the service is running.

```json
{ "status": "ok", "judge_model": "openai/gpt-4o", "openrouter_base_url": "..." }
```

### `POST /api/v1/evaluate`
Fire concurrent prompt evaluation across multiple models.

```json
{
  "prompt": "Explain async/await in Python in 3 sentences.",
  "system_prompt": "You are a concise technical expert.",
  "models": [
    { "model_id": "openai/gpt-4o-mini", "temperature": 0.7, "max_tokens": 512 },
    { "model_id": "anthropic/claude-3-haiku", "temperature": 0.7, "max_tokens": 512 },
    { "model_id": "meta-llama/llama-3-8b-instruct", "temperature": 0.7, "max_tokens": 512 }
  ]
}
```

**Response:** Per-model `response_text`, `latency_ms`, `token_usage`, `estimated_cost_usd`.

### `POST /api/v1/judge`
Grade an existing `EvaluationResponse` with LLM-as-a-Judge.

### `POST /api/v1/evaluate-and-judge`
Full pipeline in a single call — runs evaluation then immediately grades all results.

> **Interactive Swagger UI available at `/docs`** — test all endpoints without writing any code.

---

## ⚙️ Configuration

All settings are loaded from `.env`. Never commit this file — use `.env.example` as the template.

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | **required** | Your secret OpenRouter API key |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter endpoint |
| `JUDGE_MODEL` | `openai/gpt-4o` | Model used for LLM-as-a-Judge grading |
| `JUDGE_MAX_SCORE` | `10` | Upper bound of the scoring scale |
| `FASTAPI_HOST` | `127.0.0.1` | FastAPI bind address |
| `FASTAPI_PORT` | `8000` | FastAPI port |
| `STREAMLIT_PORT` | `8501` | Streamlit port |
| `REQUEST_TIMEOUT` | `60` | Per-request HTTP timeout (seconds) |

---

## 🤖 Supported Models

Any model available on [OpenRouter](https://openrouter.ai/models) can be used. Built-in cost estimates for:

| Model | Provider |
|---|---|
| `openai/gpt-4o` | OpenAI |
| `openai/gpt-4o-mini` | OpenAI |
| `anthropic/claude-3-5-sonnet` | Anthropic |
| `anthropic/claude-3-haiku` | Anthropic |
| `meta-llama/llama-3-70b-instruct` | Meta |
| `meta-llama/llama-3-8b-instruct` | Meta |
| `mistralai/mistral-7b-instruct` | Mistral AI |
| `mistralai/mixtral-8x7b-instruct` | Mistral AI |
| `google/gemini-flash-1.5` | Google |
| `google/gemini-pro-1.5` | Google |

Unknown models fall back to a default price estimate.

---

## 🔐 Security

- **No hardcoded credentials** — API keys are loaded exclusively from `.env` via `pydantic-settings`
- **`.env` is in `.gitignore`** — the file containing your real key is never committed
- **`.env.example` is committed** — a safe template with placeholder values only
- **Startup validation** — `config.py` raises a clear error at boot if the API key is a placeholder
- **`.venv/` excluded** — the entire virtual environment directory is gitignored

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with ⚡ by <a href="https://github.com/dous-dev">dous-dev</a> · Powered by <a href="https://openrouter.ai">OpenRouter</a>
</div>
