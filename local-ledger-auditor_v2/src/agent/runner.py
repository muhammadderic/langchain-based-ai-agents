"""Streaming execution runner with cumulative token-budget enforcement and trace events."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from src.agent.graph import AgentBundle
from src.budgeting.limits import truncate_message_history, truncate_text
from src.budgeting.tracker import BudgetCheckResult, TokenBudgetTracker
from src.utils.logging import sanitize_text


@dataclass(frozen=True)
class AgentTraceEvent:
    """Normalized progress event yielded during streaming agent execution."""

    kind: str  # "model" | "tool_call" | "tool_result" | "budget_stop" | "error" | "status"
    title: str
    detail: str = ""
    token_summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRunResult:
    """Final outcome of an agent run, including grounded text, trace, and budget summary."""

    answer: str
    events: list[AgentTraceEvent]
    token_summary: dict[str, Any]
    budget_stopped: bool = False
    stop_reason: str | None = None
    error: str | None = None
    history_truncated: bool = False


def _format_history_for_truncation(
    history: Sequence[Mapping[str, Any] | BaseMessage] | None,) -> list[dict[str, Any]]:
    """Convert prior conversation messages into lightweight dicts for policy truncation."""
    if not history:
        return []

    formatted: list[dict[str, Any]] = []
    for item in history:
        if isinstance(item, Mapping):
            role = str(item.get("role") or "user")
            content = str(item.get("content") or "")
            formatted.append({"role": role, "content": content})
        elif isinstance(item, HumanMessage):
            formatted.append({"role": "user", "content": str(item.content or "")})
        elif isinstance(item, AIMessage):
            formatted.append({"role": "assistant", "content": str(item.content or "")})
        elif isinstance(item, ToolMessage):
            formatted.append({"role": "tool", "content": str(item.content or "")})
        elif isinstance(item, BaseMessage):
            role = getattr(item, "type", "assistant")
            formatted.append({"role": role, "content": str(getattr(item, "content", "") or "")})
    return formatted


def _classify_provider_error(exc: Exception) -> tuple[str, str]:
    """Return a user-safe error category and sanitized message for provider/network failures."""
    sanitized = sanitize_text(str(exc)).strip() or exc.__class__.__name__
    lowered = f"{exc.__class__.__name__} {sanitized}".lower()

    if any(k in lowered for k in ("401", "403", "unauthorized", "invalid_api_key", "authentication")):
        return ("Authentication Error", f"Groq authentication failed: {sanitized}")
    if any(k in lowered for k in ("429", "rate limit", "rate_limit", "quota", "too many requests")):
        return ("Rate Limit Reached", f"Groq rate limit encountered: {sanitized}")
    if any(
        k in lowered
        for k in ("connection", "network", "timeout", "timed out", "dns", "unreachable", "ssl")
    ):
        return ("Network Error", f"Network or request error while contacting Groq: {sanitized}")
    return ("Execution Error", f"Agent execution failed: {sanitized}")


def _extract_messages_from_node_update(update_payload: Any) -> list[Any]:
    """Extract message items from a LangGraph/create_agent node update payload."""
    if not isinstance(update_payload, Mapping):
        return []
    msgs = update_payload.get("messages")
    if isinstance(msgs, list):
        return msgs
    if hasattr(msgs, "value") and isinstance(getattr(msgs, "value"), list):
        # Handle Overwrite wrapper objects if emitted by LangGraph state updates.
        return list(getattr(msgs, "value"))
    return []


def _format_tool_args_safely(tool_call: Mapping[str, Any]) -> tuple[str, bool]:
    """Format tool call arguments and flag malformed/non-dict arguments cleanly."""
    args = tool_call.get("args")
    if isinstance(args, Mapping):
        sql_arg = args.get("sql")
        if isinstance(sql_arg, str) and sql_arg.strip():
            return (sql_arg.strip(), False)
        return (str(dict(args)), False)
    return (sanitize_text(str(args)), True)


def _build_budget_stop_answer(
    partial_answer: str | None,
    check: BudgetCheckResult,
    tracker: TokenBudgetTracker,) -> str:
    """Construct a transparent final message when execution halts due to token budget rules."""
    summary = tracker.summary()
    usage_line = (
        f"Tokens used: {summary['effective_tokens']:,} / {summary['budget_limit']:,} "
        f"({summary['tier']} budget)."
    )
    reason_line = check.reason or tracker.stop_reason or "Token budget limit reached."

    if partial_answer and partial_answer.strip():
        return (
            f"{partial_answer.strip()}\n\n"
            f"**Investigation Stopped (Token Budget):** {reason_line} {usage_line} "
            "Results above reflect only queries completed before the budget stop."
        )

    return (
        f"**Investigation Incomplete (Token Budget Reached):** {reason_line} {usage_line} "
        "Select a higher token budget tier in the sidebar or ask a narrower question to continue."
    )


def stream_agent_investigation(
    bundle: AgentBundle,
    question: str,
    *,
    chat_history: Sequence[Mapping[str, Any] | BaseMessage] | None = None,
    tracker: TokenBudgetTracker | None = None,
    max_iterations: int = 8,) -> Iterator[AgentTraceEvent]:
    """Stream agent step events while enforcing cumulative token budget limits."""
    clean_question = (question or "").strip()
    if not clean_question:
        yield AgentTraceEvent(
            kind="error",
            title="Empty Question",
            detail="Please enter a question about your transactions before running the agent.",
        )
        return

    budget_tracker = tracker or TokenBudgetTracker(policy=bundle.policy)
    policy = budget_tracker.policy

    # Check token budget before making the initial model/tool iteration.
    pre_check = budget_tracker.can_continue()
    if not pre_check.allowed:
        yield AgentTraceEvent(
            kind="budget_stop",
            title="Token Budget Cap Reached",
            detail=_build_budget_stop_answer(None, pre_check, budget_tracker),
            token_summary=budget_tracker.summary(),
            metadata={"stop_code": pre_check.stop_code},
        )
        return

    prior_dicts = _format_history_for_truncation(chat_history)
    trimmed_history, history_was_truncated = truncate_message_history(prior_dicts, policy)

    input_messages: list[dict[str, Any]] = []
    for item in trimmed_history:
        role = str(item.get("role") or "user")
        content = str(item.get("content") or "")
        if role in {"user", "assistant"} and content:
            input_messages.append({"role": role, "content": content})

    bounded_question, question_truncated = truncate_text(clean_question, policy.max_history_chars)
    input_messages.append({"role": "user", "content": bounded_question})

    if history_was_truncated or question_truncated:
        yield AgentTraceEvent(
            kind="status",
            title="Context Truncated for Budget",
            detail=(
                f"Applied {policy.tier} budget limits "
                f"(history truncated={history_was_truncated}, question truncated={question_truncated})."
            ),
            token_summary=budget_tracker.summary(),
            metadata={
                "history_truncated": history_was_truncated,
                "question_truncated": question_truncated,
            },
        )

    latest_assistant_text: str | None = None
    iterations_seen = 0
    halted_by_budget = False

    try:
        stream_iter = bundle.agent.stream(
            {"messages": input_messages},
            stream_mode="updates",
            config={"callbacks": [budget_tracker]},
        )

        for chunk in stream_iter:
            # Verify budget remains available before processing/continuing across steps.
            budget_status = budget_tracker.can_continue()
            if not budget_status.allowed:
                halted_by_budget = True
                yield AgentTraceEvent(
                    kind="budget_stop",
                    title="Token Budget Cap Reached",
                    detail=_build_budget_stop_answer(
                        latest_assistant_text,
                        budget_status,
                        budget_tracker,
                    ),
                    token_summary=budget_tracker.summary(),
                    metadata={
                        "stop_code": budget_status.stop_code,
                        "partial_answer": latest_assistant_text,
                    },
                )
                break

            if not isinstance(chunk, Mapping):
                continue

            for node_name, node_payload in chunk.items():
                messages = _extract_messages_from_node_update(node_payload)
                if not messages:
                    continue

                if node_name == "model":
                    iterations_seen += 1
                    if iterations_seen > max_iterations:
                        halted_by_budget = True
                        cap_notice = BudgetCheckResult(
                            allowed=False,
                            reason=f"Reached maximum step guard ({max_iterations} model steps).",
                            stop_code="MAX_STEPS_REACHED",
                        )
                        yield AgentTraceEvent(
                            kind="budget_stop",
                            title="Step Limit Reached",
                            detail=_build_budget_stop_answer(
                                latest_assistant_text,
                                cap_notice,
                                budget_tracker,
                            ),
                            token_summary=budget_tracker.summary(),
                            metadata={"stop_code": "MAX_STEPS_REACHED"},
                        )
                        break

                    for msg in messages:
                        msg_id = getattr(msg, "id", None)
                        call_key = f"{node_name}:{iterations_seen}:{msg_id or id(msg)}"
                        usage_check = budget_tracker.record_from_message(msg, call_id=call_key)

                        tool_calls = getattr(msg, "tool_calls", None) or []
                        content_str = str(getattr(msg, "content", "") or "").strip()
                        if content_str and not tool_calls:
                            latest_assistant_text = content_str

                        yield AgentTraceEvent(
                            kind="model",
                            title=f"Model Step {iterations_seen} ({bundle.model_name})",
                            detail=sanitize_text(content_str) if content_str else "Planning next SQL step...",
                            token_summary=budget_tracker.summary(),
                            metadata={"node": node_name, "tool_call_count": len(tool_calls)},
                        )

                        for tc in tool_calls:
                            tc_dict = tc if isinstance(tc, Mapping) else {}
                            tc_name = str(tc_dict.get("name") or bundle.tool_name)
                            formatted_args, is_malformed = _format_tool_args_safely(tc_dict)
                            bounded_args, _ = truncate_text(formatted_args, policy.max_tool_result_chars)
                            yield AgentTraceEvent(
                                kind="tool_call",
                                title=f"Tool Call: {tc_name}" + (" (Malformed Args)" if is_malformed else ""),
                                detail=bounded_args,
                                token_summary=budget_tracker.summary(),
                                metadata={
                                    "tool_name": tc_name,
                                    "malformed_args": is_malformed,
                                },
                            )

                        if not usage_check.allowed:
                            halted_by_budget = True
                            yield AgentTraceEvent(
                                kind="budget_stop",
                                title="Token Budget Cap Reached",
                                detail=_build_budget_stop_answer(
                                    latest_assistant_text,
                                    usage_check,
                                    budget_tracker,
                                ),
                                token_summary=budget_tracker.summary(),
                                metadata={
                                    "stop_code": usage_check.stop_code,
                                    "partial_answer": latest_assistant_text,
                                },
                            )
                            break

                    if halted_by_budget:
                        break

                elif node_name == "tools":
                    for msg in messages:
                        tool_name = str(getattr(msg, "name", None) or bundle.tool_name)
                        raw_output = str(getattr(msg, "content", "") or "")
                        bounded_output, was_clipped = truncate_text(
                            sanitize_text(raw_output),
                            policy.max_tool_result_chars,
                        )
                        yield AgentTraceEvent(
                            kind="tool_result",
                            title=f"Tool Result: {tool_name}" + (" [Truncated]" if was_clipped else ""),
                            detail=bounded_output,
                            token_summary=budget_tracker.summary(),
                            metadata={
                                "tool_name": tool_name,
                                "truncated": was_clipped,
                            },
                        )

                else:
                    for msg in messages:
                        text_val = str(getattr(msg, "content", "") or "").strip()
                        if text_val:
                            latest_assistant_text = text_val

            if halted_by_budget:
                break

    except Exception as exc:
        err_title, err_detail = _classify_provider_error(exc)
        yield AgentTraceEvent(
            kind="error",
            title=err_title,
            detail=err_detail,
            token_summary=budget_tracker.summary(),
            metadata={"partial_answer": latest_assistant_text},
        )
        return

    if not halted_by_budget:
        final_answer = (
            latest_assistant_text.strip()
            if latest_assistant_text and latest_assistant_text.strip()
            else (
                "No final response text was generated from the ledger query. "
                "Please try rephrasing your question or increasing the token budget."
            )
        )
        yield AgentTraceEvent(
            kind="status",
            title="Investigation Complete",
            detail=final_answer,
            token_summary=budget_tracker.summary(),
            metadata={"final_answer": final_answer},
        )


def run_agent_investigation(
    bundle: AgentBundle,
    question: str,
    *,
    chat_history: Sequence[Mapping[str, Any] | BaseMessage] | None = None,
    tracker: TokenBudgetTracker | None = None,
    max_iterations: int = 8,) -> AgentRunResult:
    """Consume the streaming investigation generator and return a structured AgentRunResult."""
    budget_tracker = tracker or TokenBudgetTracker(policy=bundle.policy)
    prior_dicts = _format_history_for_truncation(chat_history)
    _, history_was_truncated = truncate_message_history(prior_dicts, budget_tracker.policy)

    events: list[AgentTraceEvent] = []
    answer_text = ""
    budget_stopped = False
    stop_reason: str | None = None
    error_text: str | None = None

    for ev in stream_agent_investigation(
        bundle=bundle,
        question=question,
        chat_history=chat_history,
        tracker=budget_tracker,
        max_iterations=max_iterations,
    ):
        events.append(ev)
        if ev.kind == "budget_stop":
            budget_stopped = True
            stop_reason = budget_tracker.stop_reason or ev.title
            answer_text = ev.detail
        elif ev.kind == "error":
            error_text = ev.detail
            partial = ev.metadata.get("partial_answer")
            answer_text = (
                f"{partial.strip()}\n\n**Error:** {ev.detail}"
                if isinstance(partial, str) and partial.strip()
                else f"**{ev.title}:** {ev.detail}"
            )
        elif ev.kind == "status" and "final_answer" in ev.metadata:
            answer_text = str(ev.metadata["final_answer"])

    return AgentRunResult(
        answer=answer_text,
        events=events,
        token_summary=budget_tracker.summary(),
        budget_stopped=budget_stopped,
        stop_reason=stop_reason,
        error=error_text,
        history_truncated=history_was_truncated,
    )