"""
PromptForge — Streamlit Analytics Dashboard
Interactive UI for running concurrent LLM evaluations and visualizing results.
Run with: streamlit run frontend/app.py
"""

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Config — must be first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PromptForge",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

API_BASE = "http://127.0.0.1:8000/api/v1"

AVAILABLE_MODELS = [
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    "anthropic/claude-3-5-sonnet",
    "anthropic/claude-3-haiku",
    "meta-llama/llama-3-70b-instruct",
    "meta-llama/llama-3-8b-instruct",
    "mistralai/mistral-7b-instruct",
    "mistralai/mixtral-8x7b-instruct",
    "google/gemini-flash-1.5",
    "google/gemini-pro-1.5",
]

MODEL_COLORS = px.colors.qualitative.Plotly

# ---------------------------------------------------------------------------
# Custom CSS — dark, modern look
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
        /* Main header gradient */
        .forge-header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            padding: 2rem 2.5rem;
            border-radius: 12px;
            margin-bottom: 1.5rem;
            border: 1px solid #e94560;
        }
        .forge-title {
            font-size: 2.8rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0;
            letter-spacing: -1px;
        }
        .forge-subtitle {
            color: #a0aec0;
            font-size: 1rem;
            margin-top: 0.4rem;
        }
        .forge-accent { color: #e94560; }

        /* Metric cards */
        .metric-card {
            background: #1a1a2e;
            border: 1px solid #2d3748;
            border-radius: 10px;
            padding: 1.2rem;
            text-align: center;
        }

        /* Winner badge */
        .winner-badge {
            background: linear-gradient(90deg, #e94560, #f6a623);
            color: white;
            padding: 0.5rem 1.2rem;
            border-radius: 20px;
            font-weight: 700;
            font-size: 1rem;
            display: inline-block;
        }

        /* Response card */
        .response-card {
            background: #1e1e2e;
            border: 1px solid #2d3748;
            border-radius: 10px;
            padding: 1.2rem;
            margin-bottom: 0.8rem;
        }
        .response-model-name {
            font-weight: 700;
            font-size: 1.05rem;
            color: #e94560;
            margin-bottom: 0.5rem;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #0d0d1a;
        }

        /* Hide Streamlit branding */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="forge-header">
        <p class="forge-title">⚡ Prompt<span class="forge-accent">Forge</span></p>
        <p class="forge-subtitle">
            Asynchronous LLMOps Evaluation Engine &nbsp;·&nbsp;
            Concurrent model testing &nbsp;·&nbsp; LLM-as-a-Judge &nbsp;·&nbsp;
            Cost & latency analytics
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — Configuration
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    api_url = st.text_input("API Base URL", value=API_BASE)

    st.markdown("---")
    st.markdown("### 📝 Prompt")
    system_prompt = st.text_area(
        "System Prompt (optional)",
        placeholder="e.g. You are a senior software engineer...",
        height=80,
    )
    user_prompt = st.text_area(
        "User Prompt *",
        placeholder="e.g. Explain the concept of async/await in Python with a code example.",
        height=120,
    )

    st.markdown("---")
    st.markdown("### 🤖 Models to Evaluate")
    selected_models = st.multiselect(
        "Select models (min. 2 recommended)",
        options=AVAILABLE_MODELS,
        default=["openai/gpt-4o-mini", "anthropic/claude-3-haiku", "meta-llama/llama-3-8b-instruct"],
    )

    st.markdown("---")
    st.markdown("### 🎛️ Generation Settings")
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.05)
    max_tokens = st.select_slider(
        "Max Tokens",
        options=[256, 512, 1024, 2048, 4096],
        value=1024,
    )

    st.markdown("---")
    run_button = st.button("🚀 Run Evaluation + Judge", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def call_api(endpoint: str, payload: dict) -> dict:
    """Synchronous HTTP call to the FastAPI backend."""
    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(f"{api_url}{endpoint}", json=payload)
            response.raise_for_status()
            return response.json()
    except httpx.ConnectError:
        st.error(
            "❌ Cannot connect to the PromptForge API. "
            "Make sure the backend is running: `python main.py`"
        )
        st.stop()
    except httpx.HTTPStatusError as exc:
        st.error(f"❌ API error {exc.response.status_code}: {exc.response.text[:500]}")
        st.stop()


def render_summary_metrics(eval_data: dict, judge_data: dict) -> None:
    """Top-row KPI cards: fastest, cheapest, best-scored model."""
    results = eval_data.get("results", [])
    scores = judge_data.get("scores", [])
    winner = judge_data.get("winner")

    successful = [r for r in results if not r.get("error")]
    if not successful:
        return

    fastest = min(successful, key=lambda r: r["latency_ms"])
    cheapest = min(successful, key=lambda r: r["estimated_cost_usd"])

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="⚡ Fastest Model",
            value=fastest["model_id"].split("/")[-1],
            delta=f"{fastest['latency_ms']:.0f} ms",
            delta_color="inverse",
        )
    with col2:
        st.metric(
            label="💰 Cheapest Model",
            value=cheapest["model_id"].split("/")[-1],
            delta=f"${cheapest['estimated_cost_usd']:.6f}",
            delta_color="inverse",
        )
    with col3:
        total_cost = sum(r["estimated_cost_usd"] for r in successful)
        st.metric(
            label="🧾 Total Batch Cost",
            value=f"${total_cost:.5f}",
            delta=f"{eval_data['total_duration_ms']:.0f} ms wall-clock",
            delta_color="off",
        )
    with col4:
        if winner:
            st.metric(
                label="🏆 Judge's Winner",
                value=winner.split("/")[-1],
            )
        else:
            st.metric(label="🏆 Judge's Winner", value="N/A")


def render_responses_tab(results: list[dict]) -> None:
    """Render each model's response text in styled cards."""
    for i, result in enumerate(results):
        model_name = result["model_id"]
        color = MODEL_COLORS[i % len(MODEL_COLORS)]

        with st.expander(f"**{model_name}**", expanded=True):
            if result.get("error"):
                st.error(f"Model call failed: {result['error']}")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Latency", f"{result['latency_ms']:.0f} ms")
                c2.metric(
                    "Tokens",
                    f"{result['token_usage']['total_tokens']:,}",
                    f"↑{result['token_usage']['completion_tokens']} completion",
                )
                c3.metric("Cost", f"${result['estimated_cost_usd']:.6f}")

                st.markdown("---")
                st.markdown(result.get("response_text", "_No response text._"))


def render_performance_tab(results: list[dict]) -> None:
    """Latency and cost bar charts side by side."""
    successful = [r for r in results if not r.get("error")]
    if not successful:
        st.warning("No successful results to visualize.")
        return

    df = pd.DataFrame(
        [
            {
                "Model": r["model_id"].split("/")[-1],
                "Full Model ID": r["model_id"],
                "Latency (ms)": r["latency_ms"],
                "Cost (USD)": r["estimated_cost_usd"],
                "Prompt Tokens": r["token_usage"]["prompt_tokens"],
                "Completion Tokens": r["token_usage"]["completion_tokens"],
            }
            for r in successful
        ]
    )

    col1, col2 = st.columns(2)

    with col1:
        fig_latency = px.bar(
            df,
            x="Model",
            y="Latency (ms)",
            title="⏱️ Response Latency per Model",
            color="Model",
            color_discrete_sequence=MODEL_COLORS,
            text_auto=".0f",
        )
        fig_latency.update_layout(
            plot_bgcolor="#1e1e2e",
            paper_bgcolor="#1e1e2e",
            font_color="#e0e0e0",
            showlegend=False,
            title_font_size=15,
        )
        fig_latency.update_traces(textfont_color="#ffffff")
        st.plotly_chart(fig_latency, use_container_width=True)

    with col2:
        fig_cost = px.bar(
            df,
            x="Model",
            y="Cost (USD)",
            title="💰 Estimated Cost per Model (USD)",
            color="Model",
            color_discrete_sequence=MODEL_COLORS,
            text_auto=".6f",
        )
        fig_cost.update_layout(
            plot_bgcolor="#1e1e2e",
            paper_bgcolor="#1e1e2e",
            font_color="#e0e0e0",
            showlegend=False,
            title_font_size=15,
        )
        fig_cost.update_traces(textfont_color="#ffffff")
        st.plotly_chart(fig_cost, use_container_width=True)

    st.markdown("#### 🪙 Token Usage Breakdown")
    fig_tokens = go.Figure(
        data=[
            go.Bar(
                name="Prompt Tokens",
                x=df["Model"],
                y=df["Prompt Tokens"],
                marker_color="#4361ee",
            ),
            go.Bar(
                name="Completion Tokens",
                x=df["Model"],
                y=df["Completion Tokens"],
                marker_color="#e94560",
            ),
        ]
    )
    fig_tokens.update_layout(
        barmode="stack",
        plot_bgcolor="#1e1e2e",
        paper_bgcolor="#1e1e2e",
        font_color="#e0e0e0",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        title_font_size=15,
        height=350,
    )
    st.plotly_chart(fig_tokens, use_container_width=True)


def render_judge_tab(scores: list[dict], winner: str | None) -> None:
    """Judge scores: winner callout, horizontal bar chart, and detail table."""
    if not scores:
        st.warning("No judge scores available.")
        return

    if winner:
        st.markdown(
            f"""
            <div style="text-align:center; padding: 1rem 0 1.5rem 0;">
                <p style="color: #a0aec0; font-size: 0.95rem; margin-bottom: 0.5rem;">
                    🏆 LLM-as-a-Judge declares the winner
                </p>
                <span class="winner-badge">{winner}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    df_scores = pd.DataFrame(
        [
            {
                "Model": s["model_id"].split("/")[-1],
                "Full Model ID": s["model_id"],
                "Score": s["score"],
                "Max Score": s["max_score"],
                "Normalized (%)": round(s["normalized_score"] * 100, 1),
                "Reasoning": s["reasoning"],
            }
            for s in scores
        ]
    ).sort_values("Score", ascending=False)

    fig_judge = px.bar(
        df_scores,
        x="Normalized (%)",
        y="Model",
        orientation="h",
        title=f"🧑‍⚖️ Judge Scores (out of {scores[0]['max_score']:.0f})",
        color="Normalized (%)",
        color_continuous_scale=["#e94560", "#f6a623", "#2ed573"],
        text="Score",
    )
    fig_judge.update_layout(
        plot_bgcolor="#1e1e2e",
        paper_bgcolor="#1e1e2e",
        font_color="#e0e0e0",
        coloraxis_showscale=False,
        title_font_size=15,
        xaxis_range=[0, 105],
        height=max(300, len(scores) * 80),
    )
    fig_judge.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    st.plotly_chart(fig_judge, use_container_width=True)

    st.markdown("#### 📋 Judge Reasoning")
    for _, row in df_scores.iterrows():
        is_winner = row["Full Model ID"] == winner
        badge = " 🏆" if is_winner else ""
        with st.expander(f"**{row['Full Model ID']}**{badge} — {row['Normalized (%)']}%"):
            st.progress(row["Normalized (%)"] / 100)
            st.markdown(f"**Score:** {row['Score']:.1f} / {row['Max Score']:.0f}")
            st.markdown(f"**Reasoning:** {row['Reasoning']}")


# ---------------------------------------------------------------------------
# Main Execution Flow
# ---------------------------------------------------------------------------

if run_button:
    if not user_prompt.strip():
        st.warning("⚠️ Please enter a user prompt before running the evaluation.")
        st.stop()

    if not selected_models:
        st.warning("⚠️ Please select at least one model.")
        st.stop()

    payload = {
        "prompt": user_prompt.strip(),
        "system_prompt": system_prompt.strip() or None,
        "models": [
            {
                "model_id": m,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            for m in selected_models
        ],
    }

    with st.spinner(
        f"⚡ Evaluating {len(selected_models)} model(s) concurrently + running judge..."
    ):
        pipeline_result = call_api("/evaluate-and-judge", payload)

    eval_data = pipeline_result.get("evaluation", {})
    judge_data = pipeline_result.get("judgment", {})

    st.session_state["eval_data"] = eval_data
    st.session_state["judge_data"] = judge_data
    st.success("✅ Evaluation complete!")


# Render results if available (persists across reruns via session_state)
if "eval_data" in st.session_state:
    eval_data = st.session_state["eval_data"]
    judge_data = st.session_state["judge_data"]

    results = eval_data.get("results", [])
    scores = judge_data.get("scores", [])
    winner = judge_data.get("winner")

    st.markdown("---")
    render_summary_metrics(eval_data, judge_data)

    st.markdown("---")
    tab_responses, tab_performance, tab_judge = st.tabs(
        ["💬 Responses", "📊 Performance", "🧑‍⚖️ Judge Scores"]
    )

    with tab_responses:
        render_responses_tab(results)

    with tab_performance:
        render_performance_tab(results)

    with tab_judge:
        render_judge_tab(scores, winner)

else:
    # Empty state — instructions
    st.markdown(
        """
        <div style="
            text-align: center;
            padding: 4rem 2rem;
            color: #4a5568;
            border: 2px dashed #2d3748;
            border-radius: 12px;
            margin-top: 2rem;
        ">
            <p style="font-size: 3rem; margin-bottom: 1rem;">⚡</p>
            <p style="font-size: 1.4rem; font-weight: 600; color: #718096;">
                Ready to forge your prompts
            </p>
            <p style="font-size: 0.95rem; margin-top: 0.5rem;">
                Enter a prompt in the sidebar, select your models, and click
                <strong>Run Evaluation + Judge</strong>.
            </p>
            <p style="font-size: 0.85rem; margin-top: 1.5rem; color: #2d3748;">
                Make sure the API backend is running:
                <code>python main.py</code>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
