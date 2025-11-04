"""Streamlit UI for arxiv-concept-explorer with budget controls, live traces, and history."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
import streamlit as st

from src.agent import AgentRunResult, StreamEvent, run_agent_stream
from src.budget import BudgetTracker
from src.config import (
    DB_PATH,
    DEFAULT_BUDGET_TIER,
    DEFAULT_MODEL_ID,
    TOKEN_BUDGET_TIERS,
    get_groq_api_key,
    get_tier_config,
)
from src.db import create_session, get_session_runs, init_db, list_sessions


def _init_app_state() -> None:
    """Initialize SQLite schema and Streamlit session state keys once per session."""
    init_db(DB_PATH)

    if "budget_tier" not in st.session_state:
        st.session_state.budget_tier = DEFAULT_BUDGET_TIER

    if "session_id" not in st.session_state:
        sessions = list_sessions(limit=1, db_path=DB_PATH)
        if sessions:
            st.session_state.session_id = sessions[0]["id"]
        else:
            created = create_session(
                title="New arXiv Exploration",
                budget_tier=st.session_state.budget_tier,
                db_path=DB_PATH,
            )
            st.session_state.session_id = created["id"]

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    if "langchain_history" not in st.session_state:
        st.session_state.langchain_history = []

    if "last_token_summary" not in st.session_state:
        tier_cfg = get_tier_config(st.session_state.budget_tier)
        st.session_state.last_token_summary = {
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "budget_tokens": tier_cfg.budget_tokens,
            "tier": tier_cfg.label,
        }

    if "loaded_session_cache" not in st.session_state:
        st.session_state.loaded_session_cache = None

    if st.session_state.loaded_session_cache != st.session_state.session_id:
        _hydrate_session_from_db(st.session_state.session_id)


def _hydrate_session_from_db(session_id: str) -> None:
    """Load persisted runs for a session into UI chat display and LangChain message history."""
    runs = get_session_runs(session_id, db_path=DB_PATH)
    display_items: list[dict[str, Any]] = []
    lc_history: list[BaseMessage] = []
    latest_summary: dict[str, Any] | None = None

    for run in runs:
        query_text = run.get("user_query", "")
        answer_text = run.get("final_answer") or ""
        traces = run.get("tool_traces") or []

        if query_text:
            display_items.append({"role": "user", "content": query_text})
            lc_history.append(HumanMessage(content=query_text))

        display_items.append(
            {
                "role": "assistant",
                "content": answer_text,
                "status": run.get("status", "completed"),
                "stop_reason": run.get("stop_reason"),
                "traces": traces,
                "token_summary": {
                    "total_tokens": run.get("total_tokens", 0),
                    "prompt_tokens": run.get("prompt_tokens", 0),
                    "completion_tokens": run.get("completion_tokens", 0),
                    "budget_tokens": run.get("budget_limit_tokens", 0),
                    "tier": run.get("budget_tier", DEFAULT_BUDGET_TIER),
                    "iterations_used": run.get("iterations_used", 0),
                },
            }
        )
        if answer_text:
            lc_history.append(AIMessage(content=answer_text))

        latest_summary = {
            "total_tokens": run.get("total_tokens", 0),
            "prompt_tokens": run.get("prompt_tokens", 0),
            "completion_tokens": run.get("completion_tokens", 0),
            "budget_tokens": run.get("budget_limit_tokens", 0),
            "tier": run.get("budget_tier", DEFAULT_BUDGET_TIER),
        }

    st.session_state.chat_messages = display_items
    st.session_state.langchain_history = lc_history
    st.session_state.loaded_session_cache = session_id

    if latest_summary:
        st.session_state.last_token_summary = latest_summary
        if latest_summary.get("tier") in TOKEN_BUDGET_TIERS:
            st.session_state.budget_tier = latest_summary["tier"]


def _render_trace_expander(traces: list[dict[str, Any]]) -> None:
    """Render saved or live tool call traces inside an expandable section."""
    if not traces:
        return
    with st.expander(f"Tool & Refinement Traces ({len(traces)} call(s))", expanded=False):
        for idx, tr in enumerate(traces, start=1):
            tool_name = tr.get("tool_name", "search_arxiv_papers")
            iter_idx = tr.get("iteration_index", idx)
            tokens_at_step = tr.get("tokens_at_step", 0)
            st.markdown(f"**Iteration {iter_idx} — `{tool_name}`** (`Tokens at step: {tokens_at_step:,}`)")
            st.caption("Arguments")
            st.json(tr.get("tool_input", {}))
            st.caption("Output")
            st.json(tr.get("tool_output", {}))


def _render_run_alerts(status: str | None, stop_reason: str | None) -> None:
    """Display clear user-facing alerts for partial budget stops or execution errors."""
    if status == "budget_stopped":
        st.warning(
            f"**Partial Synthesis (Budget / Loop Guard Triggered):** "
            f"{stop_reason or 'Stopped cleanly before exceeding token or iteration limits.'}"
        )
    elif status == "error":
        st.error(
            f"**Execution Error:** {stop_reason or 'An unexpected error occurred during execution.'}"
        )


def _render_sidebar() -> str:
    """Render token budget selector, live/final token meter, API key status, and session history."""
    with st.sidebar:
        st.header("Budget & Controls")

        tier_options = list(TOKEN_BUDGET_TIERS.keys())
        current_idx = (
            tier_options.index(st.session_state.budget_tier)
            if st.session_state.budget_tier in tier_options
            else tier_options.index(DEFAULT_BUDGET_TIER)
        )
        selected_tier = st.selectbox(
            "Token Budget Tier",
            options=tier_options,
            index=current_idx,
            help="Caps cumulative prompt + completion tokens and scales output/abstract limits.",
        )
        st.session_state.budget_tier = selected_tier
        tier_cfg = get_tier_config(selected_tier)

        st.caption(
            f"Model: `{DEFAULT_MODEL_ID}` · Max output: `{tier_cfg.max_tokens}` tok · "
            f"Max steps: `{tier_cfg.max_iterations}`"
        )

        if get_groq_api_key() is None:
            st.warning("`GROQ_API_KEY` not configured in `.env`. Add it before running a search.")

        st.divider()
        st.subheader("Token Usage Meter")
        meter_placeholder = st.empty()
        _render_token_meter(
            meter_placeholder,
            summary=st.session_state.last_token_summary,
            fallback_budget=tier_cfg.budget_tokens,
            fallback_tier=tier_cfg.label,
        )

        st.divider()
        st.subheader("Research Sessions")
        if st.button("+ New Session", use_container_width=True):
            new_sess = create_session(
                title="New arXiv Exploration",
                budget_tier=selected_tier,
                db_path=DB_PATH,
            )
            st.session_state.session_id = new_sess["id"]
            st.session_state.chat_messages = []
            st.session_state.langchain_history = []
            st.session_state.loaded_session_cache = new_sess["id"]
            st.session_state.last_token_summary = {
                "total_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "budget_tokens": tier_cfg.budget_tokens,
                "tier": tier_cfg.label,
            }
            st.rerun()

        sessions = list_sessions(limit=20, db_path=DB_PATH)
        for sess in sessions:
            sess_id = sess["id"]
            is_current = sess_id == st.session_state.session_id
            label = f"{'▶ ' if is_current else ''}{sess.get('title') or 'Untitled Session'}"
            subtitle = f"`{sess.get('budget_tier', '10K')}` · {sess.get('run_count', 0)} run(s)"
            col1, col2 = st.columns([4, 1])
            with col1:
                if st.button(
                    label,
                    key=f"sess_btn_{sess_id}",
                    use_container_width=True,
                    type="primary" if is_current else "secondary",
                ):
                    st.session_state.session_id = sess_id
                    _hydrate_session_from_db(sess_id)
                    st.rerun()
            with col2:
                st.caption(subtitle.split("·")[0].strip())

    return selected_tier, meter_placeholder


def _render_token_meter(
    container: Any,
    *,
    summary: dict[str, Any],
    fallback_budget: int,
    fallback_tier: str,) -> None:
    """Update the sidebar token usage metric and progress bar."""
    total_tok = int(summary.get("total_tokens") or 0)
    prompt_tok = int(summary.get("prompt_tokens") or 0)
    comp_tok = int(summary.get("completion_tokens") or 0)
    budget_tok = max(1, int(summary.get("budget_tokens") or fallback_budget))
    tier_label = str(summary.get("tier") or fallback_tier)
    ratio = min(1.0, max(0.0, total_tok / budget_tok))

    with container.container():
        st.metric(
            label=f"Tokens Used ({tier_label} Cap)",
            value=f"{total_tok:,} / {budget_tok:,}",
            delta=f"{max(0, budget_tok - total_tok):,} remaining",
        )
        st.progress(ratio)
        st.caption(f"Prompt: `{prompt_tok:,}` · Completion: `{comp_tok:,}`")


def _execute_query_with_live_stream(
    query: str,
    selected_tier: str,
    meter_placeholder: Any,) -> None:
    """Run the agent stream while rendering live st.status(...) updates and token counts."""
    tier_cfg = get_tier_config(selected_tier)
    tracker_preview = BudgetTracker(tier_cfg)

    with st.chat_message("assistant"):
        _render_token_meter(
            meter_placeholder,
            summary={
                "total_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "budget_tokens": tier_cfg.budget_tokens,
                "tier": tier_cfg.label,
            },
            fallback_budget=tier_cfg.budget_tokens,
            fallback_tier=tier_cfg.label,
        )

        status_box = st.status("Thinking...", state="running", expanded=True)
        live_traces: list[dict[str, Any]] = []
        final_result: AgentRunResult | None = None
        streamed_answer = ""

        for item in run_agent_stream(
            query,
            budget_tier=selected_tier,
            session_id=st.session_state.session_id,
            history_messages=st.session_state.langchain_history,
            db_path=DB_PATH,
        ):
            if isinstance(item, StreamEvent):
                if item.kind == "status":
                    status_box.update(label=item.message, state="running")
                    status_box.write(f"• {item.message}")
                elif item.kind == "tool_call":
                    status_box.update(label=item.message, state="running")
                    status_box.write(f"• {item.message}")
                elif item.kind == "tool_result":
                    status_box.update(label=item.message, state="running")
                    status_box.write(f"• {item.message}")
                    live_traces.append(
                        {
                            "iteration_index": item.iteration,
                            "tool_name": item.payload.get("tool_name", "search_arxiv_papers"),
                            "tool_input": {},
                            "tool_output": {
                                "status": item.payload.get("status"),
                                "paper_count": item.payload.get("paper_count", 0),
                                "papers": item.payload.get("papers", []),
                            },
                            "tokens_at_step": item.total_tokens,
                        }
                    )
                elif item.kind == "tokens":
                    status_box.write(f"• {item.message}")
                    _render_token_meter(
                        meter_placeholder,
                        summary={
                            "total_tokens": item.total_tokens,
                            "prompt_tokens": item.payload.get("prompt_tokens", 0),
                            "completion_tokens": item.payload.get("completion_tokens", 0),
                            "budget_tokens": item.budget_tokens or tier_cfg.budget_tokens,
                            "tier": tier_cfg.label,
                        },
                        fallback_budget=tier_cfg.budget_tokens,
                        fallback_tier=tier_cfg.label,
                    )
                elif item.kind == "warning":
                    status_box.write(f"• Budget/Loop notice: {item.message}")
                elif item.kind == "error":
                    status_box.update(label=item.message, state="error")
                    status_box.write(f"• {item.message}")
                elif item.kind == "answer":
                    streamed_answer = item.message

            elif isinstance(item, AgentRunResult):
                final_result = item

        if final_result is not None:
            end_state = (
                "error"
                if final_result.status == "error"
                else ("complete" if final_result.status == "completed" else "complete")
            )
            status_box.update(
                label=(
                    f"Finished ({final_result.status}) · "
                    f"Tokens used: {final_result.total_tokens:,} / {tier_cfg.budget_tokens:,}"
                ),
                state=end_state,
                expanded=False,
            )

            final_summary = {
                "total_tokens": final_result.total_tokens,
                "prompt_tokens": final_result.prompt_tokens,
                "completion_tokens": final_result.completion_tokens,
                "budget_tokens": tier_cfg.budget_tokens,
                "tier": tier_cfg.label,
                "iterations_used": final_result.iterations_used,
            }
            st.session_state.last_token_summary = final_summary
            _render_token_meter(
                meter_placeholder,
                summary=final_summary,
                fallback_budget=tier_cfg.budget_tokens,
                fallback_tier=tier_cfg.label,
            )

            answer_text = final_result.final_answer or streamed_answer
            _render_run_alerts(final_result.status, final_result.stop_reason)
            st.markdown(answer_text)

            traces_to_show = final_result.traces or live_traces
            _render_trace_expander(traces_to_show)

            st.session_state.chat_messages.append({"role": "user", "content": query})
            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "status": final_result.status,
                    "stop_reason": final_result.stop_reason,
                    "traces": traces_to_show,
                    "token_summary": final_summary,
                }
            )
            st.session_state.langchain_history = tracker_preview.trim_messages(
                [
                    *st.session_state.langchain_history,
                    HumanMessage(content=query),
                    AIMessage(content=answer_text),
                ]
            )
        else:
            status_box.update(label="Completed", state="complete", expanded=False)
            if streamed_answer:
                st.markdown(streamed_answer)


def main() -> None:
    """Entry point for the Streamlit arxiv-concept-explorer application."""
    st.set_page_config(
        page_title="arxiv-concept-explorer",
        page_icon="📄",
        layout="wide",
    )

    _init_app_state()

    st.title("arxiv-concept-explorer")
    st.caption(
        "Iterative arXiv literature exploration for methodologies, datasets, and baselines "
        "with `1K`–`100K` token budget enforcement."
    )

    selected_tier, meter_placeholder = _render_sidebar()

    # Render existing conversation turns for the active session.
    for item in st.session_state.chat_messages:
        role = item.get("role", "assistant")
        with st.chat_message(role):
            if role == "user":
                st.markdown(item.get("content", ""))
            else:
                _render_run_alerts(item.get("status"), item.get("stop_reason"))
                st.markdown(item.get("content", ""))
                _render_trace_expander(item.get("traces") or [])

    prompt = st.chat_input(
        "Ask about a methodology, dataset, or baseline comparison (e.g., 'DPR vs ColBERT on Natural Questions')..."
    )
    if prompt:
        cleaned = prompt.strip()
        if not cleaned:
            st.warning("Please enter a non-empty research query.")
            return
        with st.chat_message("user"):
            st.markdown(cleaned)
        _execute_query_with_live_stream(cleaned, selected_tier, meter_placeholder)


if __name__ == "__main__":
    main()