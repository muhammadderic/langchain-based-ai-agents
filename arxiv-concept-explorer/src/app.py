"""Streamlit entry point for arxiv-concept-explorer.

This is the ONLY module that imports Streamlit. Everything else
(src/agent.py, src/db/, src/budget/, src/tools.py, src/prompts.py) is
framework-agnostic and testable in isolation.

Responsibilities:
- Bootstrap the SQLite database at startup (init_db).
- Sidebar: tier selector (1K-100K), live token meter, clickable past sessions.
- Main pane: query input, live st.status(...) decision trace, structured
  Markdown synthesis, error / partial-budget alerts.
- Persist completed runs via src.agent.persist_run after the stream drains.
"""

from __future__ import annotations

import streamlit as st

from src import config
from src.agent import AgentEvent, RunResult, persist_run, run_agent_stream
from src.budget import BudgetTracker
from src.db import (
    get_cached_papers,
    get_session_runs,
    init_db,
    list_sessions,
)

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="arXiv Concept Explorer",
    page_icon="🔎",
    layout="wide",
)

# Bootstrap the database once per Streamlit process.
# init_db is idempotent (CREATE TABLE IF NOT EXISTS), so calling it on every
# rerun is safe and cheap.
init_db()


# ---------------------------------------------------------------------------
# Session state initialization (idempotent; survives Streamlit reruns)
# ---------------------------------------------------------------------------
def _init_state() -> None:
    st.session_state.setdefault("session_id", None)          # active thread
    st.session_state.setdefault("transcript", [])           # rendered messages
    st.session_state.setdefault("last_result", None)        # RunResult | None


_init_state()


# ---------------------------------------------------------------------------
# Sidebar: tier selector, token meter, history
# ---------------------------------------------------------------------------
def _render_sidebar() -> str:
    """Render the sidebar and return the selected budget tier."""
    st.sidebar.title("🔎 arXiv Concept Explorer")
    st.sidebar.caption(
        f"Model: `{config.DEFAULT_MODEL_ID}` via Groq · "
        f"single tool: `search_arxiv_papers`"
    )

    # --- Budget tier selector (1K - 100K) ---
    tiers = list(config.TOKEN_BUDGET_TIERS.keys())
    selected_tier = st.sidebar.selectbox(
        "Token budget",
        options=tiers,
        index=tiers.index(config.DEFAULT_BUDGET_TIER),
        help="Scales max_tokens, abstract trimming, and loop iteration cap.",
    )
    tier_cfg = config.get_tier_config(selected_tier)
    st.sidebar.caption(
        f"{tier_cfg.budget_tokens:,} tokens · "
        f"max {tier_cfg.max_iterations} iterations · "
        f"abstracts ≤ {tier_cfg.max_abstract_chars} chars"
    )

    # --- Live / final token meter ---
    st.sidebar.subheader("Token usage")
    result: RunResult | None = st.session_state.get("last_result")
    if result is not None and result.tracker_snapshot:
        snap = result.tracker_snapshot
        total = snap.get("total_tokens", 0)
        budget = snap.get("budget_tokens", tier_cfg.budget_tokens)
        st.sidebar.metric(
            "Tokens used",
            f"{total:,}",
            f"of {budget:,}",
        )
        st.sidebar.progress(min(1.0, total / max(1, budget)))
        st.sidebar.caption(
            f"Iterations: {snap.get('iterations', 0)} · "
            f"prompt {snap.get('prompt_tokens', 0):,} / "
            f"completion {snap.get('completion_tokens', 0):,}"
        )
    else:
        st.sidebar.metric("Tokens used", "0", f"of {tier_cfg.budget_tokens:,}")

    # --- History (clickable past sessions) ---
    st.sidebar.subheader("History")
    sessions = list_sessions(limit=20)
    if not sessions:
        st.sidebar.caption("No past sessions yet.")
    else:
        for s in sessions:
            label = f"{(s.get('title') or 'Untitled')[:40]} · {s.get('created_at', '')[:16]}"
            if st.sidebar.button(label, key=f"session_{s['id']}", use_container_width=True):
                _load_session(s["id"])

    if st.session_state.get("session_id") is not None:
        if st.sidebar.button("＋ New research thread", use_container_width=True):
            st.session_state.session_id = None
            st.session_state.transcript = []
            st.session_state.last_result = None
            st.rerun()

    return selected_tier


def _load_session(session_id: str) -> None:
    """Load a persisted session's runs into the transcript view (no re-search)."""
    runs = get_session_runs(session_id)
    st.session_state.session_id = session_id
    st.session_state.last_result = None  # we don't rehydrate a RunResult
    st.session_state.transcript = [
        {"role": "history", "session_id": session_id, "runs": runs}
    ]
    st.rerun()


# ---------------------------------------------------------------------------
# Main pane: query input, live stream, final answer
# ---------------------------------------------------------------------------
def _render_history_transcript() -> None:
    """Render persisted runs for a clicked history session."""
    for item in st.session_state.get("transcript", []):
        if item.get("role") != "history":
            continue
        runs = item.get("runs", [])
        if not runs:
            st.info("This session has no persisted runs.")
            return
        for run in runs:
            with st.container(border=True):
                st.caption(
                    f"Query: **{run.get('query', '')}** · tier "
                    f"`{run.get('tier', '?')}` · "
                    f"{run.get('total_tokens', 0):,} tokens · "
                    f"{run.get('iterations', 0)} iterations"
                )
                if run.get("stopped_early"):
                    st.warning(
                        f"Stopped early: {run.get('stop_reason', 'budget/iteration cap')}"
                    )
                st.markdown(run.get("final_answer") or "_No final answer stored._")
                traces = run.get("traces", [])
                if traces:
                    with st.expander(f"Decision trace ({len(traces)} steps)"):
                        for t in traces:
                            st.write(
                                f"**{t.get('step_type', '?')}** · "
                                f"{t.get('tool_name', '')} · "
                                f"`{str(t.get('payload', ''))[:120]}`"
                            )
                papers = run.get("papers", [])
                if papers:
                    with st.expander(f"Retrieved papers ({len(papers)})"):
                        for p in papers:
                            st.markdown(
                                f"- [{p.get('title', 'Untitled')}]({p.get('url', '')}) "
                                f"· `{p.get('arxiv_id', '?')}`"
                            )


def _render_live_event(status_container, ev: AgentEvent, token_placeholder) -> None:
    """Render one AgentEvent into the live st.status container."""
    icon = {
        "thinking": "🧠",
        "tool_call": "🔧",
        "tool_result": "📄",
        "papers": "📚",
        "tokens": "🔢",
        "final": "✅",
        "stopped": "⏹️",
        "error": "❌",
    }.get(ev.kind, "•")

    with status_container:
        st.write(f"{icon} {ev.message}")

    # Update the live token metric whenever a tokens event arrives.
    if ev.kind == "tokens":
        snap = ev.data or {}
        token_placeholder.metric(
            "Tokens used (live)",
            f"{snap.get('total_tokens', 0):,}",
            f"of {snap.get('budget_tokens', 0):,}",
        )


def _run_query(query: str, selected_tier: str) -> None:
    """Execute one agent run: live stream → persist → render final answer."""
    tracker = BudgetTracker(tier=selected_tier)

    # Ensure an active session exists (persist_run will also create one if not).
    session_id = st.session_state.get("session_id")

    # --- Live status container ---
    status = st.status(
        f"Researching “{query}” at tier {selected_tier}…",
        expanded=True,
    )
    token_placeholder = status.empty()  # will hold the live token metric

    events: list[AgentEvent] = []
    try:
        for ev in run_agent_stream(query, tracker, session_id=session_id):
            events.append(ev)
            _render_live_event(status, ev, token_placeholder)

            # Surface errors immediately, but keep looping so a partial
            # event log still gets persisted below.
            if ev.kind == "error":
                status.update(
                    label=f"Agent error: {ev.message[:80]}",
                    state="error",
                    expanded=True,
                )
    except Exception as exc:  # noqa: BLE001 - UI boundary must never crash the app
        st.error(f"Unexpected agent failure: {exc}")
        status.update(label="Agent failed", state="error", expanded=True)

    # --- Persist regardless of early stop / error (partial runs count) ---
    result = persist_run(
        query=query,
        tier=selected_tier,
        tracker=tracker,
        events=events,
        session_id=session_id,
    )

    st.session_state.session_id = result.session_id
    st.session_state.last_result = result

    # --- Finalize the status container ---
    if result.stopped_early:
        status.update(
            label=f"Stopped early — {result.stop_reason}",
            state="error",
            expanded=False,
        )
    elif any(e.kind == "error" for e in events):
        status.update(label="Completed with errors", state="error", expanded=False)
    else:
        status.update(
            label=f"Done · {result.tracker_snapshot.get('total_tokens', 0):,} tokens "
                  f"in {result.tracker_snapshot.get('iterations', 0)} iterations",
            state="complete",
            expanded=False,
        )

    # --- Alerts + final synthesis ---
    if result.stopped_early:
        st.warning(
            f"⚠️ The run hit the {selected_tier} budget/iteration cap "
            f"({result.stop_reason}). Below is the partial synthesis from the "
            f"evidence gathered so far."
        )
    if any(e.kind == "error" for e in events):
        st.error("One or more steps failed. The partial result is shown below.")

    st.subheader("Synthesis")
    if result.final_answer:
        st.markdown(result.final_answer)
    else:
        st.info("No synthesis was produced.")

    if result.papers:
        with st.expander(f"Retrieved papers ({len(result.papers)})", expanded=False):
            for p in result.papers:
                st.markdown(
                    f"- [{p.get('title', 'Untitled')}]({p.get('url', '')}) "
                    f"· `{p.get('arxiv_id', '?')}`"
                )

    # Persist the transcript entry for this render pass.
    st.session_state.transcript.append(
        {"role": "user", "content": query, "tier": selected_tier}
    )


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
def main() -> None:
    selected_tier = _render_sidebar()

    st.title("arXiv Concept Explorer")
    st.caption(
        "Ask about a research topic, methodology, dataset, or baseline "
        "comparison. The agent iteratively searches arXiv and grounds every "
        "claim in retrieved papers."
    )

    # If a history session is loaded, show its persisted runs first.
    if st.session_state.get("transcript") and any(
        t.get("role") == "history" for t in st.session_state.transcript
    ):
        _render_history_transcript()
        st.divider()

    # Query input
    with st.form("query_form", clear_on_submit=False):
        query = st.text_area(
            "Research question",
            placeholder=(
                "e.g. 'Compare retrieval-augmented generation methods: "
                "what baselines and datasets do they use?'"
            ),
            height=100,
        )
        submitted = st.form_submit_button("🔎 Research", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            _run_query(query.strip(), selected_tier)


if __name__ == "__main__":
    main()