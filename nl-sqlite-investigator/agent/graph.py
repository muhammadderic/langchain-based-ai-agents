"""LangChain agent graph, schema-first system prompt, and streaming loop."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterator

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq

from agent.budget import TokenBudgetTracker, extract_usage_from_message
from config import (
    BudgetPolicy,
    BudgetTier,
    DEFAULT_BUDGET_TIER_LABEL,
    DEFAULT_GROQ_MODEL,
    get_budget_policy,
)
from tools.sql_tool import execute_readonly_sql, sql_tool_session

SCHEMA_FIRST_SYSTEM_PROMPT: str = """You are a read-only SQLite database investigator.
Answer the user's question accurately using ONLY data retrieved from the SQLite database via `execute_readonly_sql`.

Follow this disciplined investigation workflow:
1. Discover schema first: query `SELECT name, sql FROM sqlite_master WHERE type='table'` (and views/indexes if relevant) before writing analytical queries.
2. Inspect exact columns: run `PRAGMA table_info(<table_name>)` on target tables before filtering, joining, or aggregating.
3. Run targeted read-only queries: prefer specific column projections, `WHERE` filters, aggregates, and `LIMIT` clauses over `SELECT *` on large tables.
4. Self-correct on errors: if `execute_readonly_sql` returns a syntax, table, or column error, inspect the schema/columns and issue a corrected read-only query rather than repeating a failing query.
5. Stay concise and grounded: cite exact table/column names and query findings clearly; never invent rows or attempt mutating SQL (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`)."""


class StreamPhase(StrEnum):
    """High-level step phases surfaced to the Streamlit UI."""

    THINKING = "Thinking..."
    CALLING_TOOL = "Calling tool..."
    INSPECTING_TOOL_OUTPUT = "Inspecting tool output..."
    COMPLETED = "Completed"
    BUDGET_HALTED = "Budget limit reached"


@dataclass(frozen=True)
class AgentStreamEvent:
    """Structured step event yielded while streaming the agent loop."""

    phase: StreamPhase
    node: str | None = None
    detail: str = ""
    sql_query: str | None = None
    tool_output: str | None = None
    final_answer: str | None = None
    tokens_used: int = 0
    token_budget: int = 0
    remaining_tokens: int = 0
    steps_taken: int = 0
    max_steps: int = 0
    budget_exhausted: bool = False
    halt_reason: str | None = None


def build_chat_model(
    *,
    model_name: str = DEFAULT_GROQ_MODEL,
    max_tokens: int | None = None,
    temperature: float = 0.0,) -> ChatGroq:
    """Instantiate ChatGroq configured for deterministic schema investigation."""
    kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": temperature,
    }
    if max_tokens is not None and max_tokens > 0:
        kwargs["max_tokens"] = max_tokens
    return ChatGroq(**kwargs)


def create_investigator_agent(
    *,
    model_name: str = DEFAULT_GROQ_MODEL,
    max_tokens: int | None = None,
    system_prompt: str = SCHEMA_FIRST_SYSTEM_PROMPT,):
    """Build the single-tool LangChain investigator graph via create_agent."""
    chat_model = build_chat_model(model_name=model_name, max_tokens=max_tokens)
    return create_agent(
        model=chat_model,
        tools=[execute_readonly_sql],
        system_prompt=system_prompt,
    )


def _extract_messages_from_update(payload: Any) -> list[BaseMessage]:
    """Normalize a LangGraph node update payload into a list of BaseMessages."""
    if not isinstance(payload, dict):
        return []
    raw_messages = payload.get("messages")
    if isinstance(raw_messages, list):
        return [m for m in raw_messages if isinstance(m, BaseMessage)]
    if isinstance(raw_messages, BaseMessage):
        return [raw_messages]
    return []


def _message_text(content: Any) -> str:
    """Convert string or structured content blocks into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(content).strip() if content is not None else ""


def _build_event(
    *,
    phase: StreamPhase,
    tracker: TokenBudgetTracker,
    node: str | None = None,
    detail: str = "",
    sql_query: str | None = None,
    tool_output: str | None = None,
    final_answer: str | None = None,) -> AgentStreamEvent:
    """Construct an AgentStreamEvent enriched with current budget telemetry."""
    snap = tracker.status()
    return AgentStreamEvent(
        phase=phase,
        node=node,
        detail=detail,
        sql_query=sql_query,
        tool_output=tool_output,
        final_answer=final_answer,
        tokens_used=snap.tokens_used,
        token_budget=snap.token_budget,
        remaining_tokens=snap.remaining_tokens,
        steps_taken=snap.steps_taken,
        max_steps=snap.max_steps,
        budget_exhausted=snap.exhausted,
        halt_reason=snap.reason,
    )


def stream_investigation(
    *,
    question: str,
    db_path: str | Path,
    budget_tier: BudgetPolicy | BudgetTier | str = DEFAULT_BUDGET_TIER_LABEL,
    model_name: str = DEFAULT_GROQ_MODEL,
    tracker: TokenBudgetTracker | None = None,) -> Iterator[AgentStreamEvent]:
    """Stream step-by-step investigation events while enforcing token & step limits."""
    policy = budget_tier if isinstance(budget_tier, BudgetPolicy) else get_budget_policy(budget_tier)
    budget_tracker = tracker or TokenBudgetTracker(policy)
    budget_tracker.reset()

    cleaned_question = question.strip()
    if not cleaned_question:
        yield _build_event(
            phase=StreamPhase.COMPLETED,
            tracker=budget_tracker,
            detail="No investigation question provided.",
            final_answer="Please enter a question about your SQLite database.",
        )
        return

    # Clamp initial max_tokens to policy / remaining budget
    initial_max_tokens = budget_tracker.compute_next_max_tokens()
    if initial_max_tokens <= 0:
        yield _build_event(
            phase=StreamPhase.BUDGET_HALTED,
            tracker=budget_tracker,
            detail=budget_tracker.exhaustion_reason() or "Token budget is 0.",
            halt_reason=budget_tracker.exhaustion_reason() or "Token budget is 0.",
        )
        return

    # Note: Agent recursion_limit is set generously here because our deterministic
    # TokenBudgetTracker (policy.max_steps and policy.token_budget) governs loop halts.
    agent = create_investigator_agent(
        model_name=model_name,
        max_tokens=initial_max_tokens,
    )
    inputs = {"messages": [HumanMessage(content=cleaned_question)]}
    run_config: dict[str, Any] = {
        "callbacks": [budget_tracker],
        "recursion_limit": max(policy.max_steps * 4 + 4, 12),
    }

    latest_answer = ""

    yield _build_event(
        phase=StreamPhase.THINKING,
        tracker=budget_tracker,
        node="start",
        detail=f"Starting investigation on {Path(db_path).name} ({policy.tier.value} budget).",
    )

    with sql_tool_session(db_path=db_path, policy=policy, budget_tracker=budget_tracker):
        for chunk in agent.stream(inputs, config=run_config, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue

            for node_name, node_payload in chunk.items():
                messages = _extract_messages_from_update(node_payload)

                # Reconcile message usage_metadata if callback didn't capture it
                for msg in messages:
                    if isinstance(msg, AIMessage) and budget_tracker.llm_calls == 0:
                        msg_usage = extract_usage_from_message(msg)
                        if msg_usage.effective_total > 0:
                            budget_tracker.record_usage(msg_usage, count_call=True)

                if node_name == "tools":
                    budget_tracker.record_step(1)
                    for msg in messages:
                        if isinstance(msg, ToolMessage):
                            raw_text = _message_text(msg.content)
                            bounded_text = budget_tracker.truncate_output(raw_text)
                            preview = bounded_text.splitlines()[0] if bounded_text else "Empty output"
                            yield _build_event(
                                phase=StreamPhase.INSPECTING_TOOL_OUTPUT,
                                tracker=budget_tracker,
                                node=node_name,
                                detail=f"Tool returned ({len(bounded_text)} chars): {preview}",
                                tool_output=bounded_text,
                            )
                else:
                    # Model / reasoning / response node update
                    emitted_tool_call = False
                    for msg in messages:
                        if isinstance(msg, AIMessage):
                            tool_calls = getattr(msg, "tool_calls", None) or []
                            if tool_calls:
                                emitted_tool_call = True
                                for tc in tool_calls:
                                    args = tc.get("args") if isinstance(tc, dict) else {}
                                    sql_arg = (
                                        args.get("sql_query")
                                        if isinstance(args, dict)
                                        else None
                                    )
                                    yield _build_event(
                                        phase=StreamPhase.CALLING_TOOL,
                                        tracker=budget_tracker,
                                        node=node_name,
                                        detail=f"Running read-only SQL: {sql_arg or '(query)'}",
                                        sql_query=str(sql_arg) if sql_arg is not None else None,
                                    )
                            text_out = _message_text(msg.content)
                            if text_out:
                                latest_answer = text_out

                    if not emitted_tool_call:
                        yield _build_event(
                            phase=StreamPhase.THINKING,
                            tracker=budget_tracker,
                            node=node_name,
                            detail="Synthesizing findings..." if latest_answer else "Planning next query...",
                        )

                # Enforce cumulative token & step ceilings cleanly after each node update
                if budget_tracker.is_exhausted():
                    reason = budget_tracker.exhaustion_reason() or "Budget limit reached."
                    partial_notice = (
                        f"{latest_answer}\n\n---\n**Stopped early:** {reason}"
                        if latest_answer
                        else f"**Stopped early:** {reason}"
                    )
                    yield _build_event(
                        phase=StreamPhase.BUDGET_HALTED,
                        tracker=budget_tracker,
                        node=node_name,
                        detail=reason,
                        final_answer=partial_notice,
                        tool_output=None,
                    )
                    return

    yield _build_event(
        phase=StreamPhase.COMPLETED,
        tracker=budget_tracker,
        node="end",
        detail="Investigation complete.",
        final_answer=latest_answer or "No textual response was produced.",
    )