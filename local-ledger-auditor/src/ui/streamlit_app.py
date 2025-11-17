"""
Streamlit user interface for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- File upload (CSV/SQLite), with ambiguous-SQLite-table resolution.
- Sidebar token-budget selection and live cumulative usage display.
- Natural-language question submission and live agent-step streaming
  inside st.status(...).
- Session reset, with financial data kept only in st.session_state.

All actual ingestion/normalization/ledger/agent logic is implemented in
earlier steps' modules; this file only wires them to the UI.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.agent.runner import AgentExecutionEvent, run_agent_turn
from src.budgeting.tracker import TokenBudgetTracker
from src.config import (
    DEFAULT_TOKEN_BUDGET_LABEL,
    SUPPORTED_UPLOAD_EXTENSIONS,
    TOKEN_BUDGET_TIERS,
    get_token_budget_tier,
)
from src.data.ingestion import (
    AmbiguousSQLiteSchemaError,
    IngestionError,
    load_financial_file,
)
from src.data.ledger import DuckDBLedger
from src.data.normalization import normalize_transactions

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

_DEFAULTS = {
    "ledger": None,                 # DuckDBLedger | None
    "ledger_source_label": None,    # str | None — filename shown to the user
    "import_warnings": [],          # list[str]
    "row_summary": None,            # dict | None — total/valid/invalid counts
    "tracker": None,                # TokenBudgetTracker | None
    "tracker_tier_label": None,     # str | None — tier the tracker was built for
    "messages": [],                 # canonical conversation history (BaseMessage list)
    "turns": [],                    # list[dict] — rendered chat history
    "pending_sqlite_bytes": None,   # bytes | None — held during table-selection flow
    "pending_sqlite_name": None,    # str | None
}


def _init_session_state() -> None:
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_session() -> None:
    """Explicitly close the open ledger, then clear all session state."""
    if st.session_state.get("ledger") is not None:
        st.session_state["ledger"].close()
    for key, value in _DEFAULTS.items():
        st.session_state[key] = value
    st.session_state["tier_select"] = DEFAULT_TOKEN_BUDGET_LABEL


# --------------------------------------------------------------------------
# File ingestion
# --------------------------------------------------------------------------

def _process_file(file_bytes: bytes, file_name: str, sqlite_table: str | None = None) -> None:
    """
    Run Step 3 (ingestion) -> Step 4 (normalization) -> Step 5 (ledger) on
    uploaded bytes. Writes a transient temp file only for the duration of
    parsing, then deletes it regardless of outcome.
    """
    suffix = Path(file_name).suffix.lower()
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = Path(tmp.name)

        ingestion_result = load_financial_file(tmp_path, sqlite_table=sqlite_table)
        normalization_result = normalize_transactions(ingestion_result)

        # Replace any previously loaded ledger — close the old connection
        # before dropping the reference, per DuckDBLedger's lifecycle rules.
        if st.session_state.get("ledger") is not None:
            st.session_state["ledger"].close()

        st.session_state["ledger"] = DuckDBLedger(normalization_result.dataframe)
        st.session_state["ledger_source_label"] = file_name
        st.session_state["import_warnings"] = normalization_result.warnings
        st.session_state["row_summary"] = {
            "total": normalization_result.total_rows,
            "valid": normalization_result.valid_rows,
            "invalid": normalization_result.invalid_rows,
        }
        # New data invalidates any prior conversation about the old ledger.
        st.session_state["messages"] = []
        st.session_state["turns"] = []
        st.session_state["pending_sqlite_bytes"] = None
        st.session_state["pending_sqlite_name"] = None

    except AmbiguousSQLiteSchemaError as exc:
        # Hold the bytes so the user can retry with a chosen table, without
        # re-uploading the file.
        st.session_state["pending_sqlite_bytes"] = file_bytes
        st.session_state["pending_sqlite_name"] = file_name
        st.warning(f"{exc} Enter the table name below to continue.")

    except IngestionError as exc:
        st.error(f"Could not load '{file_name}': {exc}")

    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def _render_upload_section() -> None:
    st.sidebar.subheader("1. Load your transaction data")

    # Resolve a pending ambiguous-SQLite-table prompt, if one is active.
    if st.session_state["pending_sqlite_bytes"] is not None:
        table_name = st.sidebar.text_input(
            "SQLite table name",
            key="pending_table_name",
            help="This file has multiple tables; specify which one to import.",
        )
        if st.sidebar.button("Load selected table", disabled=not table_name):
            _process_file(
                st.session_state["pending_sqlite_bytes"],
                st.session_state["pending_sqlite_name"],
                sqlite_table=table_name,
            )
            st.rerun()
        return  # Don't show a fresh uploader while a resolution is pending.

    extensions = [ext.lstrip(".") for ext in SUPPORTED_UPLOAD_EXTENSIONS]
    uploaded = st.sidebar.file_uploader(
        "Bank CSV or SQLite export",
        type=extensions,
        help=f"Supported: {', '.join(SUPPORTED_UPLOAD_EXTENSIONS)}",
    )
    if uploaded is not None:
        # Only reprocess if this is a different file than the one already loaded.
        if st.session_state["ledger_source_label"] != uploaded.name:
            _process_file(uploaded.getvalue(), uploaded.name)
            st.rerun()

    if st.session_state["ledger"] is not None:
        summary = st.session_state["row_summary"]
        st.sidebar.success(
            f"Loaded '{st.session_state['ledger_source_label']}': "
            f"{summary['valid']} valid / {summary['total']} total row(s)."
        )
        if st.session_state["import_warnings"]:
            with st.sidebar.expander(f"Import warnings ({len(st.session_state['import_warnings'])})"):
                for warning in st.session_state["import_warnings"]:
                    st.write(f"- {warning}")


# --------------------------------------------------------------------------
# Token budget sidebar
# --------------------------------------------------------------------------

def _render_budget_section() -> None:
    st.sidebar.subheader("2. Token budget")
    tier_label = st.sidebar.selectbox(
        "Cumulative budget for this session",
        options=list(TOKEN_BUDGET_TIERS.keys()),
        index=list(TOKEN_BUDGET_TIERS.keys()).index(DEFAULT_TOKEN_BUDGET_LABEL),
        key="tier_select",
    )
    st.sidebar.caption("Changing the budget starts a new cumulative count for this session.")

    needs_new_tracker = (
        st.session_state["tracker"] is None
        or st.session_state["tracker_tier_label"] != tier_label
    )
    if needs_new_tracker:
        st.session_state["tracker"] = TokenBudgetTracker(tier=get_token_budget_tier(tier_label))
        st.session_state["tracker_tier_label"] = tier_label

    tracker: TokenBudgetTracker = st.session_state["tracker"]
    status = tracker.status_summary()

    st.sidebar.metric("Tokens used", f"{status['used']} / {status['budget']}")
    st.sidebar.progress(min(status["used"] / max(status["budget"], 1), 1.0))
    if status["exhausted"]:
        st.sidebar.error("Budget exhausted for this session.")


def _render_reset_section() -> None:
    st.sidebar.subheader("3. Session")
    if st.sidebar.button("Reset session", type="secondary"):
        _reset_session()
        st.rerun()


# --------------------------------------------------------------------------
# Chat transcript
# --------------------------------------------------------------------------

def _replay_turn_status(events: list[AgentExecutionEvent], terminated_reason: str) -> None:
    """Re-render a PAST turn's recorded events inside a collapsed, static status block."""
    state = "complete" if terminated_reason == "completed" else "error"
    label = {
        "completed": "Investigation complete",
        "budget_exhausted": "Investigation stopped — budget exhausted",
        "error": "Investigation stopped — error",
        "max_iterations": "Investigation stopped — step limit reached",
        "completed_tight_budget": "Investigation complete — tight budget",
    }.get(terminated_reason, "Investigation")

    with st.status(label, state=state, expanded=False) as status_box:
        for event in events:
            _write_event(status_box, event)


def _write_event(status_box, event: AgentExecutionEvent) -> None:
    """Write one AgentExecutionEvent's content into a live or replayed status box."""
    if event.kind == "tool_call":
        status_box.write(f"🔍 Querying the ledger: `{event.tool_args.get('sql_query', '')}`")
    elif event.kind == "tool_result":
        status_box.write("📊 Received query result.")
    elif event.kind == "budget_stopped":
        status_box.write(f"⏹️ {event.content}")
    elif event.kind == "error":
        status_box.write(f"⚠️ {event.content}")
    elif event.kind == "final_answer":
        status_box.write("✅ Formulating final answer.")


def _render_chat_history() -> None:
    for turn in st.session_state["turns"]:
        with st.chat_message("user"):
            st.write(turn["question"])
        _replay_turn_status(turn["events"], turn["terminated_reason"])
        with st.chat_message("assistant"):
            st.write(turn["final_answer"])
            st.caption(
                f"Tokens used this far: {turn['token_status']['used']} / "
                f"{turn['token_status']['budget']}"
            )


def _handle_new_question(question: str) -> None:
    tracker: TokenBudgetTracker = st.session_state["tracker"]
    ledger: DuckDBLedger = st.session_state["ledger"]

    if tracker.is_exhausted:
        st.error("The token budget for this session is already exhausted. Reset the session to continue.")
        return

    with st.chat_message("user"):
        st.write(question)

    collected_events: list[AgentExecutionEvent] = []
    final_answer = ""
    terminated_reason = "completed"
    updated_messages = st.session_state["messages"]

    with st.status("Investigating…", expanded=True) as status_box:
        for event in run_agent_turn(ledger, tracker, question, prior_messages=st.session_state["messages"]):
            if event.kind == "turn_complete":
                final_answer = event.final_answer or ""
                terminated_reason = event.terminated_reason or "completed"
                updated_messages = event.messages or updated_messages
                label = {
                    "completed": "Investigation complete",
                    "budget_exhausted": "Investigation stopped — budget exhausted",
                    "error": "Investigation stopped — error",
                    "max_iterations": "Investigation stopped — step limit reached",
                    "completed_tight_budget": "Investigation complete — tight budget",
                }.get(terminated_reason, "Investigation complete")
                status_box.update(
                    label=label,
                    state="complete" if terminated_reason == "completed" else "error",
                )
            else:
                collected_events.append(event)
                _write_event(status_box, event)

    with st.chat_message("assistant"):
        st.write(final_answer)

    st.session_state["messages"] = updated_messages
    st.session_state["turns"].append({
        "question": question,
        "events": collected_events,
        "final_answer": final_answer,
        "terminated_reason": terminated_reason,
        "token_status": tracker.status_summary(),
    })


# --------------------------------------------------------------------------
# App entry point
# --------------------------------------------------------------------------

def run_app() -> None:
    st.set_page_config(page_title="Personal Finance Analysis Agent", page_icon="💰")
    _init_session_state()

    st.title("💰 Personal Finance Analysis Agent")
    st.caption("Your financial data stays local — only bounded query results and your questions are sent to the model.")

    _render_upload_section()
    _render_budget_section()
    _render_reset_section()

    if st.session_state["ledger"] is None:
        st.info("Upload a CSV or SQLite bank export in the sidebar to begin.")
        return

    _render_chat_history()

    question = st.chat_input("Ask a question about your spending…")
    if question:
        _handle_new_question(question)