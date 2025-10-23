"""Streamlit UI for the read-only SQLite investigator agent."""

from __future__ import annotations

import os
from pathlib import Path
import re

import streamlit as st

from agent.budget import TokenBudgetTracker
from agent.graph import AgentStreamEvent, StreamPhase, stream_investigation
from config import (
    DEFAULT_BUDGET_TIER_LABEL,
    DEFAULT_DATA_DIR,
    DEFAULT_GROQ_MODEL,
    PROJECT_ROOT,
    get_budget_labels,
    get_budget_policy,
)

UPLOAD_STAGING_DIR: Path = DEFAULT_DATA_DIR / ".uploads"


def _load_dotenv_if_present() -> None:
    """Load .env from project root into os.environ without overriding existing env vars."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return

    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    # Lightweight fallback if python-dotenv is not installed in the environment
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_if_present()


def _discover_local_sqlite_files() -> list[Path]:
    """Return sorted .db and .sqlite files inside DEFAULT_DATA_DIR (excluding uploads)."""
    if not DEFAULT_DATA_DIR.exists():
        return []
    files: list[Path] = []
    for ext in ("*.db", "*.sqlite"):
        for path in DEFAULT_DATA_DIR.glob(ext):
            if path.is_file() and UPLOAD_STAGING_DIR not in path.parents:
                files.append(path.resolve())
    return sorted(set(files), key=lambda p: p.name.lower())


def _save_uploaded_sqlite(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> Path:
    """Persist an uploaded SQLite file into UPLOAD_STAGING_DIR and return its Path."""
    UPLOAD_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", uploaded_file.name)
    if not safe_name.lower().endswith((".db", ".sqlite")):
        safe_name = f"{safe_name}.sqlite"
    target = (UPLOAD_STAGING_DIR / safe_name).resolve()
    target.write_bytes(uploaded_file.getvalue())
    return target


def _init_session_state() -> None:
    """Initialize session state keys for persistent display across Streamlit reruns."""
    st.session_state.setdefault("last_result", None)


def _render_token_counter(
    placeholder: st.delta_generator.DeltaGenerator,
    *,
    tokens_used: int,
    token_budget: int,
    steps_taken: int,
    max_steps: int,
    tier_label: str,) -> None:
    """Render live cumulative token and step usage inside a placeholder."""
    pct = min(100, int((tokens_used / token_budget) * 100)) if token_budget > 0 else 0
    placeholder.markdown(
        f"**Tokens used: {tokens_used:,} / {token_budget:,}** "
        f"({pct}% of `{tier_label}` budget) &nbsp;|&nbsp; "
        f"**Steps: {steps_taken} / {max_steps}**"
    )


def _render_event_entry(event: AgentStreamEvent) -> None:
    """Render a single step event inside the active st.status container."""
    badge = event.phase.value
    detail_line = f"**{badge}** — {event.detail}" if event.detail else f"**{badge}**"
    st.write(detail_line)
    if event.sql_query:
        st.code(event.sql_query, language="sql")
    if event.tool_output:
        st.caption("Tool output (truncated to budget):")
        st.code(event.tool_output, language="text")


def _render_saved_result(result: dict) -> None:
    """Render a completed or budget-halted investigation result from session state."""
    tier_label = result["tier_label"]
    token_budget = result["token_budget"]
    tokens_used = result["tokens_used"]
    prompt_tokens = result["prompt_tokens"]
    completion_tokens = result["completion_tokens"]
    steps_taken = result["steps_taken"]
    max_steps = result["max_steps"]
    budget_exhausted = result["budget_exhausted"]
    halt_reason = result["halt_reason"]
    answer = result["final_answer"]
    trace_events: list[AgentStreamEvent] = result["trace_events"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tokens Used", f"{tokens_used:,} / {token_budget:,}")
    m2.metric("Prompt / Completion", f"{prompt_tokens:,} / {completion_tokens:,}")
    m3.metric("Agent Steps", f"{steps_taken} / {max_steps}")
    m4.metric("Budget Tier", tier_label)

    with st.status(
        "Investigation trace (budget reached)" if budget_exhausted else "Investigation trace complete",
        state="error" if budget_exhausted else "complete",
        expanded=False,
    ):
        for ev in trace_events:
            _render_event_entry(ev)

    st.subheader("Investigation Answer")
    if budget_exhausted:
        st.warning(
            halt_reason
            or f"Stopped early because the {tier_label} token budget was reached."
        )
    st.markdown(answer)


def main() -> None:
    """Run the SQLite Investigator Streamlit application."""
    st.set_page_config(
        page_title="NL SQLite Investigator",
        page_icon="🗄️",
        layout="wide",
    )
    _init_session_state()

    st.title("NL SQLite Investigator")
    st.caption(
        f"Schema-first read-only SQLite investigation with `{DEFAULT_GROQ_MODEL}` via Groq "
        "and deterministic `1K–100K` token budget enforcement."
    )

    local_files = _discover_local_sqlite_files()
    tier_labels = get_budget_labels()
    default_tier_idx = (
        tier_labels.index(DEFAULT_BUDGET_TIER_LABEL)
        if DEFAULT_BUDGET_TIER_LABEL in tier_labels
        else 0
    )

    with st.sidebar:
        st.header("Database & Budget")

        uploaded_file = st.file_uploader(
            "Upload a `.db` or `.sqlite` file",
            type=["db", "sqlite"],
            help="Uploaded files are saved under data/.uploads/ and opened read-only.",
        )

        selected_db_path: Path | None = None
        if uploaded_file is not None:
            selected_db_path = _save_uploaded_sqlite(uploaded_file)
            st.success(f"Using uploaded file: `{selected_db_path.name}`")
        elif local_files:
            file_labels = [p.name for p in local_files]
            default_file_idx = (
                file_labels.index("sample.sqlite") if "sample.sqlite" in file_labels else 0
            )
            chosen_label = st.selectbox(
                "Select local SQLite database (`data/`)",
                options=file_labels,
                index=default_file_idx,
            )
            selected_db_path = local_files[file_labels.index(chosen_label)]
        else:
            st.info(
                f"No `.db` or `.sqlite` files found in `{DEFAULT_DATA_DIR}`. "
                "Upload one above or generate `data/sample.sqlite`."
            )

        selected_tier = st.select_slider(
            "Token Budget Tier",
            options=tier_labels,
            value=tier_labels[default_tier_idx],
            help="Controls cumulative token cap, per-call max_tokens, tool truncation, and max steps.",
        )
        policy = get_budget_policy(selected_tier)
        st.caption(
            f"Policy: **max_output_tokens**={policy.max_output_tokens}, "
            f"**tool_cap**={policy.max_tool_output_chars:,} chars, "
            f"**max_steps**={policy.max_steps}"
        )

        if st.button("Clear Saved Result", width="stretch"):
            st.session_state["last_result"] = None
            st.rerun()

    if selected_db_path is not None:
        st.markdown(f"**Target Database:** `{selected_db_path}` *(read-only `mode=ro`)*")

    question = st.text_area(
        "Investigation Question",
        placeholder=(
            "Example: Inspect the database schema and columns, then find any anomalies, "
            "missing foreign keys, or top totals."
        ),
        height=110,
    )
    run_clicked = st.button(
        "Run Investigation",
        type="primary",
        disabled=selected_db_path is None,
    )

    if run_clicked:
        if not os.environ.get("GROQ_API_KEY"):
            st.error(
                "Missing `GROQ_API_KEY`. Add it to your environment or `.env` file before running."
            )
        elif not question.strip():
            st.warning("Please enter an investigation question first.")
        elif selected_db_path is None or not selected_db_path.exists():
            st.error("Selected SQLite file does not exist.")
        else:
            tracker = TokenBudgetTracker(policy)
            trace_events: list[AgentStreamEvent] = []
            latest_event: AgentStreamEvent | None = None

            live_counter = st.empty()
            _render_token_counter(
                live_counter,
                tokens_used=0,
                token_budget=policy.token_budget,
                steps_taken=0,
                max_steps=policy.max_steps,
                tier_label=policy.tier.value,
            )

            with st.status(
                f"Investigating `{selected_db_path.name}` ({policy.tier.value} budget)...",
                state="running",
                expanded=True,
            ) as status:
                try:
                    for event in stream_investigation(
                        question=question.strip(),
                        db_path=selected_db_path,
                        budget_tier=policy,
                        tracker=tracker,
                    ):
                        trace_events.append(event)
                        latest_event = event
                        _render_event_entry(event)
                        _render_token_counter(
                            live_counter,
                            tokens_used=event.tokens_used,
                            token_budget=event.token_budget or policy.token_budget,
                            steps_taken=event.steps_taken,
                            max_steps=event.max_steps or policy.max_steps,
                            tier_label=policy.tier.value,
                        )
                        status.update(
                            label=f"{event.phase.value} — Tokens used: {event.tokens_used:,} / {policy.token_budget:,}",
                            state="running",
                            expanded=True,
                        )
                except Exception as exc:
                    status.update(
                        label="Investigation failed with an error",
                        state="error",
                        expanded=True,
                    )
                    st.error(f"Agent execution error: {exc}")
                    return

                final_exhausted = bool(
                    (latest_event and latest_event.budget_exhausted) or tracker.is_exhausted()
                )
                final_snap = tracker.status()
                status.update(
                    label=(
                        f"Budget limit reached — Tokens used: {final_snap.tokens_used:,} / {policy.token_budget:,}"
                        if final_exhausted
                        else f"Complete — Tokens used: {final_snap.tokens_used:,} / {policy.token_budget:,}"
                    ),
                    state="error" if final_exhausted else "complete",
                    expanded=False,
                )

            final_answer = (
                latest_event.final_answer
                if latest_event and latest_event.final_answer
                else "No final answer returned."
            )
            st.session_state["last_result"] = {
                "tier_label": policy.tier.value,
                "token_budget": policy.token_budget,
                "tokens_used": final_snap.tokens_used,
                "prompt_tokens": final_snap.prompt_tokens,
                "completion_tokens": final_snap.completion_tokens,
                "steps_taken": final_snap.steps_taken,
                "max_steps": policy.max_steps,
                "budget_exhausted": final_exhausted,
                "halt_reason": final_snap.reason,
                "final_answer": final_answer,
                "trace_events": trace_events,
            }
            live_counter.empty()
            st.rerun()

    if st.session_state.get("last_result") is not None:
        st.divider()
        _render_saved_result(st.session_state["last_result"])


if __name__ == "__main__":
    main()