"""LangChain agent wiring, update-stream orchestration, budget enforcement, and DB persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Iterator

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq

from src.budget import BudgetTracker, estimate_tokens
from src.config import (
    DB_PATH,
    DEFAULT_BUDGET_TIER,
    DEFAULT_MODEL_ID,
    get_groq_api_key,
    get_tier_config,
)
from src.db import (
    create_run,
    create_session,
    finalize_run,
    log_tool_trace,
    upsert_cached_papers,
)
from src.prompts import build_system_prompt
from src.tools import search_arxiv_papers


@dataclass
class StreamEvent:
    """Structured event yielded during agent execution for live UI rendering."""

    kind: str  # "status" | "tool_call" | "tool_result" | "tokens" | "answer" | "warning" | "error"
    message: str
    iteration: int = 0
    total_tokens: int = 0
    budget_tokens: int = 0
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRunResult:
    """Final outcome of an agent run after stream completion or early stop."""

    session_id: str
    run_id: str
    status: str  # "completed" | "budget_stopped" | "error"
    stop_reason: str | None
    final_answer: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    iterations_used: int
    papers_cached: int
    traces: list[dict[str, Any]] = field(default_factory=list)


def build_chat_model(
    tracker: BudgetTracker,
    *,
    api_key: str | None = None,
    temperature: float = 0.2,) -> ChatGroq:
    """Instantiate ChatGroq configured for openai/gpt-oss-20b and the active budget tier."""
    resolved_key = api_key or get_groq_api_key(strict=True)
    max_toks = max(1, tracker.effective_max_tokens())
    return ChatGroq(
        model=DEFAULT_MODEL_ID,
        api_key=resolved_key,
        temperature=temperature,
        max_tokens=max_toks,
    )


def build_research_agent(
    tracker: BudgetTracker,
    *,
    api_key: str | None = None,
    temperature: float = 0.2,):
    """Build the single-tool LangChain agent using create_agent and search_arxiv_papers."""
    llm = build_chat_model(tracker, api_key=api_key, temperature=temperature)
    system_prompt = build_system_prompt(
        budget_tier=tracker.tier_label,
        budget_tokens=tracker.budget_tokens,
        remaining_tokens=tracker.remaining_tokens(),
        max_iterations=tracker.tier_config.max_iterations,
    )
    return create_agent(
        model=llm,
        tools=[search_arxiv_papers],
        system_prompt=system_prompt,
    )


def _extract_text_content(content: Any) -> str:
    """Normalize string or content-block list message content into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p.strip() for p in parts if p.strip()).strip()
    return str(content or "").strip()


def _parse_tool_output(raw_content: Any) -> dict[str, Any]:
    """Parse JSON tool output into a dictionary while safely handling raw strings."""
    text = _extract_text_content(raw_content)
    if not text:
        return {"status": "empty", "papers": []}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        return {"status": "ok", "data": parsed, "papers": []}
    except (TypeError, json.JSONDecodeError):
        return {"status": "raw_text", "raw": text, "papers": []}


def _build_initial_messages(
    history_messages: list[BaseMessage] | None,
    user_query: str,
    tracker: BudgetTracker,) -> list[BaseMessage]:
    """Assemble trimmed prior messages plus the current user query."""
    cleaned_query = (user_query or "").strip()
    prior = tracker.trim_messages(list(history_messages or []))
    return [*prior, HumanMessage(content=cleaned_query)]


def _synthesize_fallback_answer(
    user_query: str,
    collected_papers: dict[str, dict[str, Any]],
    stop_reason: str | None,) -> str:
    """Build a grounded partial summary from retrieved papers if stopped before a final reply."""
    lines: list[str] = [
        "### Partial Synthesis (Budget / Iteration Limit Reached)",
        f"**Query:** {user_query.strip()}",
    ]
    if stop_reason:
        lines.append(f"**Stop Reason:** {stop_reason}")

    if not collected_papers:
        lines.append(
            "\nNo verified arXiv papers were retrieved before stopping. "
            "Try a higher token budget tier (`5K`–`100K`) or a more focused search query."
        )
        return "\n".join(lines)

    lines.append("\n### Retrieved Papers Grounded in Tool Results")
    for paper in list(collected_papers.values())[:8]:
        arxiv_id = paper.get("arxiv_id", "unknown")
        title = paper.get("title", "Untitled")
        abs_url = paper.get("abs_url") or f"https://arxiv.org/abs/{arxiv_id}"
        pub_date = paper.get("published_date") or "n/a"
        cats = ", ".join(paper.get("categories") or []) or "n/a"
        abstract = paper.get("abstract") or ""
        lines.append(
            f"- **[{title}]({abs_url})** (`arXiv:{arxiv_id}`, `{pub_date}`, `{cats}`): {abstract}"
        )
    return "\n".join(lines)


def run_agent_stream(
    user_query: str,
    *,
    budget_tier: str = DEFAULT_BUDGET_TIER,
    session_id: str | None = None,
    history_messages: list[BaseMessage] | None = None,
    api_key: str | None = None,
    db_path=DB_PATH,) -> Iterator[StreamEvent | AgentRunResult]:
    """Stream agent updates with token budget enforcement and persist run telemetry to SQLite."""
    cleaned_query = (user_query or "").strip()
    tier_cfg = get_tier_config(budget_tier)
    tracker = BudgetTracker(tier_cfg)

    active_session_id = session_id
    if not active_session_id:
        created_session = create_session(
            title=cleaned_query[:80] or "arXiv Exploration",
            budget_tier=tier_cfg.label,
            db_path=db_path,
        )
        active_session_id = created_session["id"]

    run_record = create_run(
        session_id=active_session_id,
        user_query=cleaned_query,
        budget_tier=tier_cfg.label,
        budget_limit_tokens=tier_cfg.budget_tokens,
        db_path=db_path,
    )
    run_id = run_record["id"]

    collected_papers: dict[str, dict[str, Any]] = {}
    traces: list[dict[str, Any]] = []
    final_answer = ""
    run_status = "completed"
    stop_reason: str | None = None
    step_counter = 0

    try:
        if not cleaned_query:
            run_status = "error"
            stop_reason = "Empty user query."
            final_answer = "Please enter a research topic, methodology, dataset, or baseline query."
            yield StreamEvent(
                kind="error",
                message=final_answer,
                iteration=0,
                total_tokens=0,
                budget_tokens=tracker.budget_tokens,
            )
            return

        # Validate API key before starting the stream so UI can display a clear error.
        resolved_key = get_groq_api_key(strict=True) if api_key is None else api_key
        if not resolved_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Configure GROQ_API_KEY in .env before running the agent."
            )

        messages = _build_initial_messages(history_messages, cleaned_query, tracker)
        upcoming_tokens = estimate_tokens(messages)
        if tracker.should_stop(upcoming_input_tokens=upcoming_tokens):
            run_status = "budget_stopped"
            stop_reason = tracker.stop_reason or "Token budget too small to start iteration."
            final_answer = _synthesize_fallback_answer(cleaned_query, collected_papers, stop_reason)
            yield StreamEvent(
                kind="warning",
                message=stop_reason,
                iteration=tracker.iterations,
                total_tokens=tracker.total_tokens,
                budget_tokens=tracker.budget_tokens,
            )
            yield StreamEvent(
                kind="answer",
                message=final_answer,
                iteration=tracker.iterations,
                total_tokens=tracker.total_tokens,
                budget_tokens=tracker.budget_tokens,
            )
            return

        agent = build_research_agent(tracker, api_key=resolved_key)
        recursion_limit = max(4, tier_cfg.max_iterations * 3 + 2)

        yield StreamEvent(
            kind="status",
            message="Thinking...",
            iteration=0,
            total_tokens=tracker.total_tokens,
            budget_tokens=tracker.budget_tokens,
        )

        pending_tool_calls: dict[str, dict[str, Any]] = {}

        for update_chunk in agent.stream(
            {"messages": messages},
            config={"callbacks": [tracker], "recursion_limit": recursion_limit},
            stream_mode="updates",
        ):
            if not isinstance(update_chunk, dict):
                continue

            for node_name, node_update in update_chunk.items():
                if not isinstance(node_update, dict):
                    continue
                node_messages = node_update.get("messages") or []
                if not isinstance(node_messages, list):
                    continue

                for msg in node_messages:
                    if isinstance(msg, AIMessage):
                        tokens_before = tracker.total_tokens
                        tracker.record_message_usage(
                            msg,
                            fallback_input=cleaned_query if tracker.iterations == 0 else None,
                            count_iteration=False,
                        )
                        if tracker.total_tokens == tokens_before:
                            # Ensure iteration count advances even when on_llm_end didn't fire.
                            tracker.iterations += 1

                        step_counter = tracker.iterations
                        yield StreamEvent(
                            kind="tokens",
                            message=(
                                f"Tokens used: {tracker.total_tokens:,} / {tracker.budget_tokens:,} "
                                f"({tracker.tier_label})"
                            ),
                            iteration=step_counter,
                            total_tokens=tracker.total_tokens,
                            budget_tokens=tracker.budget_tokens,
                            payload={
                                "prompt_tokens": tracker.prompt_tokens,
                                "completion_tokens": tracker.completion_tokens,
                                "remaining_tokens": tracker.remaining_tokens(),
                            },
                        )

                        tool_calls = getattr(msg, "tool_calls", None) or []
                        if tool_calls:
                            for tc in tool_calls:
                                tc_id = str(tc.get("id") or f"call_{step_counter}_{len(pending_tool_calls)}")
                                tc_name = str(tc.get("name") or "search_arxiv_papers")
                                tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                                pending_tool_calls[tc_id] = {
                                    "name": tc_name,
                                    "args": tc_args,
                                    "iteration": step_counter,
                                }
                                args_summary = ", ".join(
                                    f"{k}={v!r}" for k, v in tc_args.items()
                                )
                                yield StreamEvent(
                                    kind="tool_call",
                                    message=f"Calling tool: {tc_name}({args_summary})",
                                    iteration=step_counter,
                                    total_tokens=tracker.total_tokens,
                                    budget_tokens=tracker.budget_tokens,
                                    payload={"tool_name": tc_name, "tool_input": tc_args},
                                )
                        else:
                            msg_text = _extract_text_content(msg.content)
                            if msg_text:
                                final_answer = msg_text

                    elif isinstance(msg, ToolMessage):
                        tool_call_id = str(getattr(msg, "tool_call_id", "") or "")
                        matched_call = pending_tool_calls.pop(tool_call_id, None)
                        tool_name = (
                            matched_call["name"]
                            if matched_call
                            else (getattr(msg, "name", None) or "search_arxiv_papers")
                        )
                        tool_input = matched_call["args"] if matched_call else {}
                        iter_idx = matched_call["iteration"] if matched_call else max(1, step_counter)

                        parsed_output = _parse_tool_output(msg.content)
                        trimmed_output = tracker.trim_tool_output(parsed_output)

                        papers_list = (
                            trimmed_output.get("papers")
                            if isinstance(trimmed_output, dict)
                            and isinstance(trimmed_output.get("papers"), list)
                            else []
                        )
                        for p in papers_list:
                            if isinstance(p, dict) and p.get("arxiv_id"):
                                collected_papers[str(p["arxiv_id"])] = p

                        trace_record = {
                            "iteration_index": iter_idx,
                            "tool_name": tool_name,
                            "tool_input": tool_input,
                            "tool_output": trimmed_output,
                            "tokens_at_step": tracker.total_tokens,
                        }
                        traces.append(trace_record)
                        log_tool_trace(
                            run_id=run_id,
                            iteration_index=iter_idx,
                            tool_name=tool_name,
                            tool_input=tool_input,
                            tool_output=trimmed_output,
                            tokens_at_step=tracker.total_tokens,
                            db_path=db_path,
                        )

                        paper_count = len(papers_list)
                        status_label = (
                            trimmed_output.get("status", "ok")
                            if isinstance(trimmed_output, dict)
                            else "ok"
                        )
                        yield StreamEvent(
                            kind="tool_result",
                            message=(
                                f"Inspecting tool output... ({tool_name}: {status_label}, "
                                f"{paper_count} paper(s))"
                            ),
                            iteration=iter_idx,
                            total_tokens=tracker.total_tokens,
                            budget_tokens=tracker.budget_tokens,
                            payload={
                                "tool_name": tool_name,
                                "status": status_label,
                                "paper_count": paper_count,
                                "papers": papers_list,
                            },
                        )

            # Check budget & iteration limits after each streamed step.
            if tracker.should_stop():
                run_status = "budget_stopped"
                stop_reason = tracker.stop_reason
                yield StreamEvent(
                    kind="warning",
                    message=stop_reason or "Budget or iteration limit reached; halting loop.",
                    iteration=tracker.iterations,
                    total_tokens=tracker.total_tokens,
                    budget_tokens=tracker.budget_tokens,
                )
                break

            if not final_answer and node_name != "tools":
                yield StreamEvent(
                    kind="status",
                    message="Thinking...",
                    iteration=tracker.iterations,
                    total_tokens=tracker.total_tokens,
                    budget_tokens=tracker.budget_tokens,
                )

        if not final_answer:
            final_answer = _synthesize_fallback_answer(cleaned_query, collected_papers, stop_reason)

        yield StreamEvent(
            kind="answer",
            message=final_answer,
            iteration=tracker.iterations,
            total_tokens=tracker.total_tokens,
            budget_tokens=tracker.budget_tokens,
        )

    except Exception as exc:
        run_status = "error"
        stop_reason = f"{type(exc).__name__}: {exc}"
        if not final_answer:
            final_answer = _synthesize_fallback_answer(cleaned_query, collected_papers, stop_reason)
        yield StreamEvent(
            kind="error",
            message=f"Agent execution halted due to error: {exc}",
            iteration=tracker.iterations,
            total_tokens=tracker.total_tokens,
            budget_tokens=tracker.budget_tokens,
        )
        yield StreamEvent(
            kind="answer",
            message=final_answer,
            iteration=tracker.iterations,
            total_tokens=tracker.total_tokens,
            budget_tokens=tracker.budget_tokens,
        )

    finally:
        papers_cached = upsert_cached_papers(
            list(collected_papers.values()),
            run_id=run_id,
            db_path=db_path,
        )
        finalize_run(
            run_id=run_id,
            prompt_tokens=tracker.prompt_tokens,
            completion_tokens=tracker.completion_tokens,
            total_tokens=tracker.total_tokens,
            iterations_used=tracker.iterations,
            status=run_status,
            stop_reason=stop_reason,
            final_answer=final_answer,
            db_path=db_path,
        )

    yield AgentRunResult(
        session_id=active_session_id,
        run_id=run_id,
        status=run_status,
        stop_reason=stop_reason,
        final_answer=final_answer,
        prompt_tokens=tracker.prompt_tokens,
        completion_tokens=tracker.completion_tokens,
        total_tokens=tracker.total_tokens,
        iterations_used=tracker.iterations,
        papers_cached=papers_cached,
        traces=traces,
    )