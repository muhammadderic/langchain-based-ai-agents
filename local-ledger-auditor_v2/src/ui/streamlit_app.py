"""Streamlit user interface for the Personal Finance Analysis Agent."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.agent.graph import AgentConfigurationError, build_finance_agent
from src.agent.runner import AgentTraceEvent, stream_agent_investigation
from src.budgeting.limits import get_budget_policy
from src.budgeting.tracker import TokenBudgetTracker
from src.config import (
    DEFAULT_BUDGET_TIER,
    SUPPORTED_UPLOAD_EXTENSIONS,
    TOKEN_BUDGET_OPTIONS,
    AppConfig,
    load_config,
)
from src.data.ingestion import (
    IngestionError,
    IngestionResult,
    list_sqlite_tables,
    load_csv_ledger,
    load_sqlite_ledger,
)
from src.data.ledger import DuckDBLedgerManager, LedgerError
from src.data.normalization import (
    CANONICAL_COLUMNS,
    ColumnMappingRequiredError,
    ColumnMappingRequirement,
    NormalizationError,
    NormalizationResult,
    OPTIONAL_CANONICAL_FIELDS,
    REQUIRED_CANONICAL_FIELDS,
    normalize_transactions,
)
from src.utils.logging import get_logger, sanitize_text


def _init_session_state(cfg: AppConfig) -> None:
    """Initialize session-scoped ledger, budget, mapping, and chat state."""
    if "budget_tier" not in st.session_state:
        st.session_state.budget_tier = (
            cfg.default_budget_tier if cfg.default_budget_tier in TOKEN_BUDGET_OPTIONS else DEFAULT_BUDGET_TIER
        )
    if "ledger_manager" not in st.session_state:
        st.session_state.ledger_manager = DuckDBLedgerManager()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "cumulative_tokens_used" not in st.session_state:
        st.session_state.cumulative_tokens_used = 0
    if "last_token_summary" not in st.session_state:
        st.session_state.last_token_summary = None
    if "upload_bytes" not in st.session_state:
        st.session_state.upload_bytes = None
    if "upload_name" not in st.session_state:
        st.session_state.upload_name = None
    if "sqlite_tables" not in st.session_state:
        st.session_state.sqlite_tables = []
    if "selected_sqlite_table" not in st.session_state:
        st.session_state.selected_sqlite_table = None
    if "mapping_requirement" not in st.session_state:
        st.session_state.mapping_requirement = None
    if "explicit_column_mapping" not in st.session_state:
        st.session_state.explicit_column_mapping = None
    if "normalization_result" not in st.session_state:
        st.session_state.normalization_result = None
    if "ingestion_result" not in st.session_state:
        st.session_state.ingestion_result = None
    if "ledger_error" not in st.session_state:
        st.session_state.ledger_error = None


def _reset_session(cfg: AppConfig) -> None:
    """Clear active ledger data, DuckDB state, mapping overrides, and chat history."""
    ledger: DuckDBLedgerManager | None = st.session_state.get("ledger_manager")
    if ledger is not None:
        ledger.close()

    keys_to_clear = [
        "budget_tier",
        "ledger_manager",
        "messages",
        "cumulative_tokens_used",
        "last_token_summary",
        "upload_bytes",
        "upload_name",
        "sqlite_tables",
        "selected_sqlite_table",
        "mapping_requirement",
        "explicit_column_mapping",
        "normalization_result",
        "ingestion_result",
        "ledger_error",
        "uploader_nonce",
    ]
    for key in keys_to_clear:
        st.session_state.pop(key, None)

    st.session_state.uploader_nonce = 1
    _init_session_state(cfg)


def _process_uploaded_source(
    cfg: AppConfig,
    logger: Any,
    *,
    table_name: str | None = None,
    explicit_mapping: dict[str, str | None] | None = None,) -> None:
    """Ingest, normalize, and register the currently stored upload in DuckDB."""
    raw_bytes: bytes | None = st.session_state.get("upload_bytes")
    file_name: str | None = st.session_state.get("upload_name")
    ledger: DuckDBLedgerManager = st.session_state.ledger_manager

    st.session_state.ledger_error = None
    st.session_state.mapping_requirement = None

    if not raw_bytes or not file_name:
        ledger.reset_ledger()
        st.session_state.ingestion_result = None
        st.session_state.normalization_result = None
        return

    lower_name = file_name.lower()
    is_sqlite = lower_name.endswith((".sqlite", ".sqlite3", ".db"))

    try:
        if is_sqlite:
            tables = list_sqlite_tables(
                raw_bytes,
                max_upload_bytes=cfg.max_upload_bytes,
                source_name_override=file_name,
            )
            st.session_state.sqlite_tables = tables
            chosen_table = table_name or st.session_state.get("selected_sqlite_table")
            if not chosen_table and len(tables) == 1:
                chosen_table = tables[0]
            st.session_state.selected_sqlite_table = chosen_table

            ingested: IngestionResult = load_sqlite_ledger(
                raw_bytes,
                table_name=chosen_table,
                max_upload_bytes=cfg.max_upload_bytes,
                source_name_override=file_name,
            )
        else:
            st.session_state.sqlite_tables = []
            st.session_state.selected_sqlite_table = None
            ingested = load_csv_ledger(
                raw_bytes,
                max_upload_bytes=cfg.max_upload_bytes,
                source_name_override=file_name,
            )

        norm_result: NormalizationResult = normalize_transactions(
            ingested.dataframe,
            explicit_mapping=explicit_mapping,
        )
        ledger.register_dataframe(norm_result.dataframe)

        st.session_state.ingestion_result = ingested
        st.session_state.normalization_result = norm_result
        st.session_state.ledger_error = None
        logger.info(
            "Loaded ledger source='%s' rows=%d rejected=%d",
            sanitize_text(file_name),
            norm_result.normalized_row_count,
            norm_result.rejected_row_count,
        )

    except ColumnMappingRequiredError as exc:
        ledger.reset_ledger()
        st.session_state.normalization_result = None
        st.session_state.mapping_requirement = exc.requirement
        st.session_state.ledger_error = sanitize_text(str(exc))

    except (IngestionError, NormalizationError, LedgerError) as exc:
        ledger.reset_ledger()
        st.session_state.normalization_result = None
        st.session_state.ledger_error = sanitize_text(str(exc))
        logger.warning("Ledger import issue: %s", sanitize_text(str(exc)))


def _render_column_mapper(cfg: AppConfig, logger: Any, req: ColumnMappingRequirement) -> None:
    """Render an inline fallback form when required columns need user selection."""
    st.warning("Column mapping needed before normalizing this ledger.")
    options_with_none: list[str] = ["(None)"] + req.available_columns
    selected_map: dict[str, str | None] = dict(req.detected_mapping)

    with st.form("column_mapping_form"):
        st.caption(f"Missing required fields: {', '.join(req.missing_fields)}")
        for field_name in (*REQUIRED_CANONICAL_FIELDS, *OPTIONAL_CANONICAL_FIELDS):
            current_val = req.detected_mapping.get(field_name)
            default_idx = (
                options_with_none.index(current_val)
                if current_val in options_with_none
                else 0
            )
            label = f"{field_name} *" if field_name in REQUIRED_CANONICAL_FIELDS else field_name
            choice = st.selectbox(label, options=options_with_none, index=default_idx, key=f"map_{field_name}")
            selected_map[field_name] = None if choice == "(None)" else choice

        submitted = st.form_submit_button("Apply Column Mapping")
        if submitted:
            st.session_state.explicit_column_mapping = selected_map
            _process_uploaded_source(
                cfg,
                logger,
                table_name=st.session_state.get("selected_sqlite_table"),
                explicit_mapping=selected_map,
            )
            st.rerun()


def _render_sidebar(cfg: AppConfig, logger: Any) -> None:
    """Render sidebar controls for token budget, file ingestion, diagnostics, and session reset."""
    with st.sidebar:
        st.header("Controls & Ledger")

        if not cfg.has_groq_api_key:
            st.error("`GROQ_API_KEY` is missing. Add it to your local `.env` or environment.")

        selected_tier = st.selectbox(
            "Cumulative Token Budget",
            options=list(TOKEN_BUDGET_OPTIONS),
            index=list(TOKEN_BUDGET_OPTIONS).index(st.session_state.budget_tier),
            help="Scales per-call output limits, history/result truncation, and cumulative token cap.",
        )
        if selected_tier != st.session_state.budget_tier:
            st.session_state.budget_tier = selected_tier

        policy = get_budget_policy(st.session_state.budget_tier)
        used_tokens = int(st.session_state.cumulative_tokens_used or 0)
        st.metric(
            label="Cumulative Token Usage",
            value=f"{used_tokens:,} / {policy.max_cumulative_tokens:,}",
            delta=f"{max(0, policy.max_cumulative_tokens - used_tokens):,} remaining",
        )

        st.divider()

        nonce = st.session_state.get("uploader_nonce", 0)
        ext_labels = [e.lstrip(".") for e in SUPPORTED_UPLOAD_EXTENSIONS]
        uploaded_file = st.file_uploader(
            "Upload Bank CSV or SQLite Ledger",
            type=ext_labels,
            key=f"ledger_uploader_{nonce}",
            help="Data stays local to this session; only bounded SQL query results are sent to Groq.",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            if (
                file_bytes != st.session_state.get("upload_bytes")
                or uploaded_file.name != st.session_state.get("upload_name")
            ):
                st.session_state.upload_bytes = file_bytes
                st.session_state.upload_name = uploaded_file.name
                st.session_state.explicit_column_mapping = None
                st.session_state.selected_sqlite_table = None
                _process_uploaded_source(cfg, logger)

        sqlite_tables: list[str] = st.session_state.get("sqlite_tables") or []
        if len(sqlite_tables) > 1:
            current_table = st.session_state.get("selected_sqlite_table")
            default_idx = sqlite_tables.index(current_table) if current_table in sqlite_tables else 0
            chosen_table = st.selectbox(
                "SQLite Ledger Table",
                options=sqlite_tables,
                index=default_idx,
            )
            if chosen_table != current_table:
                st.session_state.selected_sqlite_table = chosen_table
                _process_uploaded_source(
                    cfg,
                    logger,
                    table_name=chosen_table,
                    explicit_mapping=st.session_state.get("explicit_column_mapping"),
                )

        if st.session_state.get("ledger_error"):
            st.error(st.session_state.ledger_error)

        mapping_req: ColumnMappingRequirement | None = st.session_state.get("mapping_requirement")
        if mapping_req is not None:
            _render_column_mapper(cfg, logger, mapping_req)

        norm_res: NormalizationResult | None = st.session_state.get("normalization_result")
        ingested_res: IngestionResult | None = st.session_state.get("ingestion_result")
        if norm_res is not None and ingested_res is not None:
            st.caption(
                f"Active source: `{sanitize_text(ingested_res.source_name)}` "
                f"({norm_res.normalized_row_count:,} normalized / {norm_res.input_row_count:,} raw rows)"
            )
            if norm_res.rejected_row_count > 0:
                st.warning(f"Rejected invalid rows: {norm_res.rejected_row_count:,}")

            combined_warnings = list(ingested_res.warnings) + list(norm_res.warnings)
            if combined_warnings:
                with st.expander(f"Import Warnings ({len(combined_warnings)})", expanded=False):
                    for warn in combined_warnings:
                        st.write(f"- {sanitize_text(warn)}")

        st.divider()
        if st.button("Reset Session", use_container_width=True):
            _reset_session(cfg)
            st.rerun()


def _format_trace_event(event: AgentTraceEvent) -> str:
    """Format a single streaming trace event cleanly inside st.status(...)."""
    tokens = event.token_summary or {}
    tok_suffix = ""
    if "effective_tokens" in tokens and "budget_limit" in tokens:
        tok_suffix = f" — `{int(tokens['effective_tokens']):,}/{int(tokens['budget_limit']):,} tokens`"

    header = f"**{sanitize_text(event.title)}**{tok_suffix}"
    if not event.detail:
        return header
    return f"{header}\n\n{sanitize_text(event.detail)}"


def _render_grounded_answer(
    answer_markdown: str,
    *,
    token_summary: dict[str, Any],
    budget_stopped: bool,
    stop_reason: str | None,) -> None:
    """Render the agent answer with clear grounding notes and cumulative token accounting."""
    st.markdown(answer_markdown)

    used = int(token_summary.get("effective_tokens") or st.session_state.cumulative_tokens_used or 0)
    limit = int(token_summary.get("budget_limit") or get_budget_policy(st.session_state.budget_tier).max_cumulative_tokens)
    tier = str(token_summary.get("tier") or st.session_state.budget_tier)

    st.caption(
        f"Cumulative tokens: **{used:,} / {limit:,}** ({tier} budget) • "
        "Measured figures come from read-only SQL queries; duplicate/subscription flags are "
        "heuristic candidates for user review rather than confirmed facts."
    )

    if budget_stopped and stop_reason:
        st.info(f"Budget stop notice: {sanitize_text(stop_reason)}")


def render_app() -> None:
    """Render the complete Streamlit application."""
    st.set_page_config(
        page_title="Personal Finance Analysis Agent",
        page_icon="💹",
        layout="wide",
    )

    cfg = load_config()
    logger = get_logger("finance_agent.ui", level=cfg.log_level, sensitive_values=[cfg.groq_api_key or ""])
    _init_session_state(cfg)

    st.title("Personal Finance Analysis Agent")
    st.caption(
        "Local CSV & SQLite transaction investigation powered by DuckDB SQL and Groq "
        f"(`{cfg.groq_model}`). Your raw ledger stays in this session."
    )

    _render_sidebar(cfg, logger)

    ledger: DuckDBLedgerManager = st.session_state.ledger_manager
    if not ledger.is_loaded:
        st.info(
            "Upload a supported bank **CSV** or **SQLite** ledger in the sidebar to begin querying "
            f"your transactions (`{', '.join(CANONICAL_COLUMNS)}`)."
        )
        return

    # Render existing conversation history.
    for msg in st.session_state.messages:
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            if role == "assistant":
                _render_grounded_answer(
                    str(msg.get("content") or ""),
                    token_summary=msg.get("token_summary") or {},
                    budget_stopped=bool(msg.get("budget_stopped", False)),
                    stop_reason=msg.get("stop_reason"),
                )
            else:
                st.markdown(str(msg.get("content") or ""))

    prompt = st.chat_input("Ask about spending spikes, categories, merchants, or duplicate subscriptions...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            bundle = build_finance_agent(
                ledger=ledger,
                budget_tier=st.session_state.budget_tier,
                config=cfg,
            )
        except AgentConfigurationError as exc:
            err_msg = sanitize_text(str(exc))
            st.error(err_msg)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"**Configuration Error:** {err_msg}",
                    "token_summary": {},
                }
            )
            return

        # Carry prior cumulative usage into the tracker for the active session budget.
        prior_used = int(st.session_state.cumulative_tokens_used or 0)
        tracker = TokenBudgetTracker(policy=bundle.policy, total_tokens=prior_used)

        final_answer = ""
        latest_summary = tracker.summary()
        budget_stopped = False
        stop_reason: str | None = None

        prior_history = st.session_state.messages[:-1]

        with st.status("Investigating ledger with DuckDB SQL...", expanded=True) as status_box:
            for event in stream_agent_investigation(
                bundle=bundle,
                question=prompt,
                chat_history=prior_history,
                tracker=tracker,
            ):
                if event.token_summary:
                    latest_summary = event.token_summary
                st.markdown(_format_trace_event(event))

                if event.kind == "budget_stop":
                    budget_stopped = True
                    stop_reason = tracker.stop_reason or event.title
                    final_answer = event.detail
                elif event.kind == "error":
                    partial = event.metadata.get("partial_answer")
                    final_answer = (
                        f"{partial.strip()}\n\n**{sanitize_text(event.title)}:** {sanitize_text(event.detail)}"
                        if isinstance(partial, str) and partial.strip()
                        else f"**{sanitize_text(event.title)}:** {sanitize_text(event.detail)}"
                    )
                elif event.kind == "status" and "final_answer" in event.metadata:
                    final_answer = str(event.metadata["final_answer"])

            if not final_answer:
                final_answer = (
                    "Investigation finished without a text summary. "
                    "Try rephrasing your question or selecting a higher token budget."
                )

            used_after_run = int(
                latest_summary.get("effective_tokens") or tracker.effective_tokens
            )
            st.session_state.cumulative_tokens_used = used_after_run
            st.session_state.last_token_summary = latest_summary

            status_label = (
                f"Stopped at token budget ({used_after_run:,}/{bundle.policy.max_cumulative_tokens:,})"
                if budget_stopped
                else f"Investigation complete ({used_after_run:,}/{bundle.policy.max_cumulative_tokens:,} tokens)"
            )
            status_box.update(label=status_label, state="complete" if not budget_stopped else "error", expanded=False)

        _render_grounded_answer(
            final_answer,
            token_summary=latest_summary,
            budget_stopped=budget_stopped,
            stop_reason=stop_reason,
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_answer,
                "token_summary": latest_summary,
                "budget_stopped": budget_stopped,
                "stop_reason": stop_reason,
            }
        )