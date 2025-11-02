"""LangChain agent wiring and budget-controlled stream orchestration.

Responsibilities (strictly scoped to Step 7):
- Build ``ChatGroq(model=...)`` + ``create_agent`` with the single
  ``search_arxiv_papers`` tool and the tier-aware system prompt.
- Stream ``agent.stream(..., stream_mode="updates")`` as a generator of
  human-readable progress events for Step 8's ``st.status(...)``.
- Enforce ``BudgetTracker`` stop conditions between streamed updates and
  break the generator cleanly when the budget or iteration cap is hit.
- Expose ``persist_run()`` so the UI can write the run + traces + papers
  to SQLite after the generator finishes (no DB writes inside the generator).

No Streamlit imports here; no direct sqlite3 usage. Persistence is delegated
to ``src.db`` helpers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq

from src import config
from src.budget import BudgetCallbackHandler, BudgetTracker, StopDecision
from src.db import (
    create_run,
    create_session,
    finalize_run,
    log_tool_trace,
    touch_session,
    upsert_cached_papers,
)
from src.prompts import build_system_prompt
from src.tools import search_arxiv_papers, set_active_tracker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public event / result shapes
# ---------------------------------------------------------------------------
@dataclass
class AgentEvent:
    """One human-readable progress event yielded from the stream.

    ``kind`` lets Step 8 style events (e.g. ``st.status`` labels) without
    string-parsing the message. ``data`` carries structured payloads for DB
    trace logging (tool args/results, token deltas).
    """

    kind: str  # "thinking" | "tool_call" | "tool_result" | "tokens" | "final" | "stopped" | "error"
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Aggregated outcome of one agent run, used by Step 8 to persist."""

    session_id: str
    run_id: str
    tier: str
    final_answer: str
    events: list[AgentEvent]
    tracker_snapshot: dict[str, Any]
    stopped_early: bool
    stop_reason: Optional[str]
    papers: list[dict[str, Any]]  # normalized arXiv records seen in tool results


# ---------------------------------------------------------------------------
# Model + agent factory
# ---------------------------------------------------------------------------
def build_llm(tracker: BudgetTracker) -> ChatGroq:
    """Instantiate ChatGroq for the active tier with budget-derived max_tokens.

    ``max_tokens`` is capped by the tier's per-call allowance so a single
    completion can never blow past the remaining budget on its own; the
    tracker's ``next_max_tokens()`` shrinks this further as the run proceeds.
    """
    api_key = config.get_groq_api_key(strict=True)
    return ChatGroq(
        model=config.DEFAULT_MODEL_ID,
        api_key=api_key,
        temperature=0.0,
        max_tokens=tracker.next_max_tokens(),
        max_retries=2,
        timeout=60.0,
    )


def build_agent(tracker: BudgetTracker):
    """Assemble the single-tool agent with the tier-aware system prompt."""
    llm = build_llm(tracker)
    return create_agent(
        model=llm,
        tools=[search_arxiv_papers],
        system_prompt=build_system_prompt(tracker.tier),
    )


# ---------------------------------------------------------------------------
# Event extraction helpers (pure, no side effects)
# ---------------------------------------------------------------------------
def _extract_papers_from_tool_message(msg: ToolMessage) -> list[dict[str, Any]]:
    """Best-effort parse of arXiv IDs/titles from the tool's text payload.

    The tool emits blocks containing ``arXiv ID: <id>`` and ``URL: <url>`` lines.
    We parse those into normalized records for DB caching; if parsing fails we
    simply return an empty list (the agent still sees the full text).
    """
    import re

    text = msg.content if isinstance(msg.content, str) else str(msg.content)
    blocks = re.split(r"\n\[\d+\]", text)
    papers: list[dict[str, Any]] = []
    for block in blocks:
        id_match = re.search(r"arXiv ID:\s*(\S+)", block)
        if not id_match:
            continue
        title_match = re.search(r"\]\s*(.+)", block)
        url_match = re.search(r"URL:\s*(\S+)", block)
        papers.append(
            {
                "arxiv_id": id_match.group(1).strip(),
                "title": (title_match.group(1).strip() if title_match else ""),
                "url": (url_match.group(1).strip() if url_match else ""),
            }
        )
    return papers


def _summarize_tool_call(tool_call: dict[str, Any]) -> str:
    """Render a compact 'Calling tool: name(args)' string for the UI."""
    name = tool_call.get("name", "tool")
    args = tool_call.get("args", {}) or {}
    parts = []
    for key in ("query", "categories", "sort_by", "max_results"):
        if key in args and args[key] not in (None, "", []):
            parts.append(f"{key}={args[key]!r}")
    return f"Calling tool: {name}({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Core stream generator
# ---------------------------------------------------------------------------
def run_agent_stream(
    query: str,
    tracker: BudgetTracker,
    *,
    session_id: Optional[str] = None,
) -> Iterator[AgentEvent]:
    """Stream one research run as progress events, enforcing budget stops.

    Yields ``AgentEvent`` objects in order: thinking → tool_call → tool_result
    → tokens → (repeat) → final. If ``tracker.should_stop()`` fires between
    updates, yields a ``stopped`` event and breaks the generator — no further
    LLM calls are made.

    The caller (Step 8) is responsible for creating the session/run rows and
    calling ``persist_run()`` after this generator is exhausted.
    """
    # Bind the tracker so src/tools.py trims abstracts against it.
    set_active_tracker(tracker)

    agent = build_agent(tracker)
    callback = BudgetCallbackHandler(tracker)

    # Seed the conversation with the user query. The system prompt is already
    # baked into the agent by create_agent, so we only send the human turn.
    messages = [HumanMessage(content=query)]

    try:
        yield AgentEvent("thinking", f"Thinking... (tier {tracker.tier})")

        stream = agent.stream(
            {"messages": messages},
            stream_mode="updates",
            config={"callbacks": [callback]},
        )

        final_answer = ""
        seen_papers: list[dict[str, Any]] = []

        for chunk in stream:
            # chunk is a dict of node_name -> node_output. Each yielded update
            # is one graph step; we inspect the tracker AFTER each step so a
            # stop decision breaks before the next LLM call.
            for node_name, node_output in chunk.items():
                msgs = (node_output or {}).get("messages", []) if isinstance(node_output, dict) else []

                for msg in msgs:
                    if isinstance(msg, AIMessage):
                        # Tool calls requested by the model.
                        for tc in (msg.tool_calls or []):
                            yield AgentEvent(
                                "tool_call",
                                _summarize_tool_call(tc),
                                data={"tool": tc.get("name"), "args": tc.get("args", {})},
                            )
                        # Final text answer (no tool calls → model is done).
                        if msg.content and not msg.tool_calls:
                            final_answer = msg.content if isinstance(msg.content, str) else str(msg.content)
                            yield AgentEvent("final", final_answer)

                    elif isinstance(msg, ToolMessage):
                        text = msg.content if isinstance(msg.content, str) else str(msg.content)
                        yield AgentEvent(
                            "tool_result",
                            "Inspecting tool output...",
                            data={"tool_call_id": msg.tool_call_id, "preview": text[:200]},
                        )
                        papers = _extract_papers_from_tool_message(msg)
                        if papers:
                            seen_papers.extend(papers)
                            # Log each paper as a trace so Step 8 can persist.
                            yield AgentEvent(
                                "papers",
                                f"Retrieved {len(papers)} paper(s)",
                                data={"papers": papers},
                            )

            # Budget / iteration gate: check AFTER each yielded update.
            decision: StopDecision = tracker.should_stop()
            if decision.should_stop:
                yield AgentEvent(
                    "stopped",
                    f"Stopping early: {decision.reason}",
                    data={"kind": decision.kind, "reason": decision.reason},
                )
                if not final_answer:
                    final_answer = (
                        "Search stopped before a full synthesis was produced "
                        f"({decision.reason}). Partial evidence gathered above."
                    )
                break

        # Emit a final token-usage event after the loop (or after the break).
        snap = tracker.snapshot()
        yield AgentEvent(
            "tokens",
            f"Tokens used: {snap.get('total_tokens', 0)} / {snap.get('budget_tokens', 0)} "
            f"(iterations: {snap.get('iterations', 0)})",
            data=snap,
        )

        if not final_answer:
            final_answer = "No synthesis was produced (empty stream)."

        # Attach the collected papers to the last event's data for the caller
        # to persist. We store them on the tracker snapshot for convenience.
        snap["_papers"] = seen_papers

    except Exception as exc:  # noqa: BLE001 - stream boundary must surface errors as events
        logger.exception("Agent stream failed for query=%r", query)
        yield AgentEvent(
            "error",
            f"Agent run failed: {exc}",
            data={"error": str(exc)},
        )

    finally:
        # Always clear the tracker binding so the next run starts clean.
        set_active_tracker(None)


# ---------------------------------------------------------------------------
# Persistence helper (called by Step 8 AFTER the generator drains)
# ---------------------------------------------------------------------------
def persist_run(
    *,
    query: str,
    tier: str,
    tracker: BudgetTracker,
    events: list[AgentEvent],
    session_id: Optional[str] = None,
) -> RunResult:
    """Write the finished run, its traces, and papers to SQLite.

    Aligned to the actual src/db signatures:
      - create_session(...) -> dict   (read the 'id' key)
      - create_run(session_id, user_query, budget_tier, budget_limit_tokens) -> dict
      - log_tool_trace(run_id, iteration_index, tool_name, tool_input, tool_output, tokens_at_step)
      - finalize_run(run_id, *, prompt_tokens, completion_tokens, total_tokens,
                     iterations_used, status, stop_reason, final_answer)
      - upsert_cached_papers(papers, run_id=run_id)

    Returns a RunResult the UI can render.
    """
    # 1) Session lifecycle. The query lives on the session title (per schema).
    if session_id is None:
        created = create_session(title=query[:80], budget_tier=tier)
        session_id = _read_id(created, ("id", "session_id"))
    else:
        touch_session(session_id, budget_tier=tier, title=query[:80])

    # 2) Create the run row — query + tier + limit are all required args here.
    created_run = create_run(
        session_id=session_id,
        user_query=query,
        budget_tier=tier,
        budget_limit_tokens=tracker.total_cap,
    )
    run_id = _read_id(created_run, ("id", "run_id"))

    # 3) Replay AgentEvents into the tool_traces table.
    #    Your schema wants ONE row per tool invocation with (input, output, iter, tokens).
    #    Agent events come in pairs: "tool_call" (input) then "tool_result" (output).
    papers: list[dict[str, Any]] = []
    final_answer = ""
    stopped_early = False
    stop_reason: Optional[str] = None

    pending_call: Optional[dict[str, Any]] = None   # tool_call awaiting its result
    iteration_index = 0

    for ev in events:
        if ev.kind == "tool_call":
            pending_call = {
                "tool_name": ev.data.get("tool") or "search_arxiv_papers",
                "tool_input": ev.data.get("args", {}),
            }
        elif ev.kind == "tool_result":
            iteration_index += 1
            call = pending_call or {"tool_name": "search_arxiv_papers", "tool_input": {}}
            log_tool_trace(
                run_id=run_id,
                iteration_index=iteration_index,
                tool_name=call["tool_name"],
                tool_input=call["tool_input"],
                tool_output={"preview": ev.data.get("preview", "")},
                tokens_at_step=tracker.total_tokens,
            )
            pending_call = None
        elif ev.kind == "papers":
            papers.extend(ev.data.get("papers", []))
        elif ev.kind == "final":
            final_answer = ev.message
        elif ev.kind == "stopped":
            stopped_early = True
            stop_reason = ev.data.get("reason")

    # Orphan tool_call (stream broke before a result) — log it so the trace is complete.
    if pending_call is not None:
        iteration_index += 1
        log_tool_trace(
            run_id=run_id,
            iteration_index=iteration_index,
            tool_name=pending_call["tool_name"],
            tool_input=pending_call["tool_input"],
            tool_output={"note": "no result — stream ended before tool output"},
            tokens_at_step=tracker.total_tokens,
        )

    # 4) Cache papers (dedupe by arxiv_id), associated with this run.
    deduped = {p["arxiv_id"]: p for p in papers if p.get("arxiv_id")}
    if deduped:
        upsert_cached_papers(list(deduped.values()), run_id=run_id)

    # 5) Finalize the run with token totals + final answer.
    snap = tracker.snapshot()
    finalize_run(
        run_id=run_id,
        prompt_tokens=snap.get("prompt_tokens", 0),
        completion_tokens=snap.get("completion_tokens", 0),
        total_tokens=snap.get("total_tokens", 0),
        iterations_used=snap.get("iterations", 0),
        status="stopped" if stopped_early else "completed",
        stop_reason=stop_reason,
        final_answer=final_answer,
    )

    return RunResult(
        session_id=session_id,
        run_id=run_id,
        tier=tier,
        final_answer=final_answer,
        events=events,
        tracker_snapshot=snap,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        papers=list(deduped.values()),
    )


def _read_id(obj: Any, keys: tuple[str, ...]) -> str:
    """Pull the first matching id key out of a create_session/create_run result."""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k]:
                return str(obj[k])
        # Fallback: first value that looks like an id
        raise KeyError(f"None of {keys} found in DB result keys={list(obj.keys())}")
    raise TypeError(f"Unexpected DB result type: {type(obj)!r}")