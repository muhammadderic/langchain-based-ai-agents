"""
Agent execution and live streaming for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- Drive the agent one graph step at a time via agent.stream(stream_mode=
  "updates"), checking the token budget and rescaling max_tokens before
  every step — this is what makes Step 7's budget enforcement actually
  bite, rather than letting the agent's internal tool-calling loop run to
  completion unsupervised.
- Convert raw LangGraph stream chunks into structured, UI-friendly
  AgentExecutionEvent objects (model activity, tool calls, tool results,
  final answer, budget-stopped, error).
- Maintain the canonical (untruncated) conversation history separately from
  the transient, budget-truncated view actually sent to the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from src.agent.graph import SYSTEM_PROMPT, build_finance_agent
from src.budgeting.limits import (
    SAFETY_MARGIN_TOKENS,
    MIN_OUTPUT_TOKENS,
    build_budget_status_note,
    estimate_tokens,
    scaled_max_output_tokens,
    truncate_message_history,
    truncate_tool_result_json,
)
from src.config import MODEL_NAME, MODEL_TEMPERATURE
from src.budgeting.tracker import BudgetExhaustedError, TokenBudgetTracker
from src.data.ledger import DuckDBLedger

# Defensive cap, independent of token-budget accounting: guarantees the loop
# cannot spin forever even if token usage metadata were ever unreliable.
MAX_OUTER_ITERATIONS = 25

# Floor below which we refuse to truncate message history further — an
# empty prompt isn't useful even if the budget is nearly exhausted.
MIN_INPUT_TOKEN_FLOOR = 200


@dataclass
class AgentExecutionEvent:
    """One structured, UI-renderable unit of live agent progress."""
    kind: str  # "model_thinking" | "tool_call" | "tool_result" | "final_answer"
               # | "budget_stopped" | "error" | "turn_complete"
    content: str | None = None
    tool_name: str | None = None
    tool_args: dict | None = None
    token_status: dict = field(default_factory=dict)
    # Populated only on the final "turn_complete" event:
    final_answer: str | None = None
    terminated_reason: str | None = None  # "completed" | "budget_exhausted" | "error" | "max_iterations"
    messages: list[BaseMessage] | None = None


def _estimate_prompt_tokens(ledger: DuckDBLedger, messages: list[BaseMessage]) -> int:
    """
    Rough pre-call estimate covering the system prompt, the tool's dynamic
    schema-based description, and the current message history — used only
    to decide truncation and budget-safety, never as the authoritative count.
    """
    overhead = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(ledger.schema_summary())
    history = sum(estimate_tokens(str(m.content)) for m in messages)
    return overhead + history


def _build_truncated_view(
    ledger: DuckDBLedger,
    full_messages: list[BaseMessage],
    input_token_budget: int,
) -> list[BaseMessage]:
    """
    Build the transient, model-facing message list: history trimmed to fit
    the budget, with any oversized ToolMessage content shrunk in its own
    copy only. full_messages (the canonical history) is never mutated.
    """
    trimmed = truncate_message_history(full_messages, max(input_token_budget, MIN_INPUT_TOKEN_FLOOR))

    per_message_budget = max(input_token_budget // max(len(trimmed), 1), 50)
    view: list[BaseMessage] = []
    for msg in trimmed:
        if isinstance(msg, ToolMessage) and isinstance(msg.content, str):
            shrunk_content = truncate_tool_result_json(msg.content, per_message_budget)
            if shrunk_content != msg.content:
                view.append(ToolMessage(content=shrunk_content, tool_call_id=msg.tool_call_id))
                continue
        view.append(msg)
    return view


def _force_final_answer(tracker: TokenBudgetTracker, full_messages: list[BaseMessage]) -> str:
    """
    Called only when the budget can no longer safely cover another
    tool-calling round. Rather than returning a canned "ran out of budget"
    string, make ONE direct, tool-less call asking the model to synthesize
    its best possible answer from whatever tool results are already in
    full_messages — a genuine, grounded answer, just under tighter output
    constraints.
    """
    remaining = tracker.remaining_tokens
    max_out = max(min(remaining - 20, tracker.tier.max_output_tokens), MIN_OUTPUT_TOKENS)

    model = ChatGroq(
        model=MODEL_NAME,
        temperature=MODEL_TEMPERATURE,
        max_tokens=max_out,
        callbacks=[tracker.get_callback_handler()],
    )
    finalize_instruction = HumanMessage(content=(
        "[System note] Token budget is nearly exhausted. Do NOT request "
        "further tool calls. Using ONLY the information already gathered "
        "above, give your best concise, grounded answer now. If what's "
        "gathered so far is not enough to fully answer, say so plainly "
        "rather than guessing."
    ))
    response = model.invoke([SystemMessage(content=SYSTEM_PROMPT)] + full_messages + [finalize_instruction])
    return str(response.content)


def run_agent_turn(
    ledger: DuckDBLedger,
    tracker: TokenBudgetTracker,
    user_question: str,
    prior_messages: list[BaseMessage] | None = None,
) -> Iterator[AgentExecutionEvent]:
    """
    Execute one user turn, streaming structured events live as the agent
    investigates. Always ends with exactly one "turn_complete" event.

    Args:
        ledger: This session's DuckDBLedger (Step 5).
        tracker: This session's TokenBudgetTracker (Step 7), already
            initialized with the user's selected tier.
        user_question: The natural-language question for this turn.
        prior_messages: The canonical (untruncated) history from earlier
            turns in this session, if any — enables multi-turn conversation
            within the same cumulative budget.
    """
    full_messages: list[BaseMessage] = list(prior_messages or [])
    full_messages.append(HumanMessage(content=user_question))

    iterations = 0
    while True:
        iterations += 1
        if iterations > MAX_OUTER_ITERATIONS:
            yield AgentExecutionEvent(
                kind="turn_complete",
                terminated_reason="max_iterations",
                final_answer=(
                    "I stopped investigating after reaching the maximum number "
                    "of steps for a single question. Here is what I found so far."
                ),
                messages=full_messages,
                token_status=tracker.status_summary(),
            )
            return

        # --- 1. Budget gate, estimated against the CURRENT (untruncated) history ---
        estimated_prompt = _estimate_prompt_tokens(ledger, full_messages)
        try:
            tracker.ensure_can_proceed(estimated_next_prompt_tokens=estimated_prompt)
        except BudgetExhaustedError as exc:
            yield AgentExecutionEvent(kind="budget_stopped", content=str(exc), token_status=tracker.status_summary())

            has_evidence = any(isinstance(m, ToolMessage) for m in full_messages)
            if has_evidence and tracker.remaining_tokens > MIN_OUTPUT_TOKENS:
                try:
                    final_answer = _force_final_answer(tracker, full_messages)
                    full_messages.append(AIMessage(content=final_answer))
                    yield AgentExecutionEvent(kind="final_answer", content=final_answer, token_status=tracker.status_summary())
                    yield AgentExecutionEvent(
                        kind="turn_complete",
                        terminated_reason="completed_tight_budget",
                        final_answer=final_answer,
                        messages=full_messages,
                        token_status=tracker.status_summary(),
                    )
                    return
                except Exception:
                    pass  # fall through to the honest message below

            yield AgentExecutionEvent(
                kind="turn_complete",
                terminated_reason="budget_exhausted",
                final_answer=(
                    "The token budget was too small to gather any data before "
                    "running out. Try a smaller/more specific question, or "
                    "increase the token budget tier."
                ),
                messages=full_messages,
                token_status=tracker.status_summary(),
            )
            return

        # --- 2. Rescale max_tokens and truncate input to fit, THEN rebuild the agent ---
        remaining = tracker.remaining_tokens
        max_out = scaled_max_output_tokens(tracker.tier, remaining)
        input_budget = max(remaining - max_out - SAFETY_MARGIN_TOKENS, MIN_INPUT_TOKEN_FLOOR)
        model_view = _build_truncated_view(ledger, full_messages, input_budget)
        model_view.append(HumanMessage(content=build_budget_status_note(tracker)))

        agent = build_finance_agent(ledger, tracker, max_output_tokens=max_out)

        # --- 3. Pull exactly ONE graph step, then stop driving this stream ---
        try:
            stream_iter = agent.stream({"messages": model_view}, stream_mode="updates")
            chunk = next(stream_iter, None)
        except Exception as exc:  # Groq auth errors, rate limits, network failures, etc.
            yield AgentExecutionEvent(kind="error", content=f"Model call failed: {exc}", token_status=tracker.status_summary())
            yield AgentExecutionEvent(
                kind="turn_complete",
                terminated_reason="error",
                final_answer="I couldn't complete this investigation due to an error reaching the model.",
                messages=full_messages,
                token_status=tracker.status_summary(),
            )
            return

        if chunk is None:
            # Stream produced no further step — nothing left for the agent to do.
            yield AgentExecutionEvent(
                kind="turn_complete",
                terminated_reason="completed",
                final_answer="I didn't receive a response to investigate further.",
                messages=full_messages,
                token_status=tracker.status_summary(),
            )
            return

        # --- 4. Process the step's new messages, keyed by node name but
        #        dispatched by MESSAGE TYPE (robust to node-name differences
        #        across LangChain versions). ---
        new_messages: list[BaseMessage] = []
        for node_name, node_update in chunk.items():
            for msg in node_update.get("messages", []):
                new_messages.append(msg)

                if isinstance(msg, AIMessage):
                    tool_calls = getattr(msg, "tool_calls", None) or []
                    if tool_calls:
                        for call in tool_calls:
                            yield AgentExecutionEvent(
                                kind="tool_call",
                                tool_name=call.get("name"),
                                tool_args=call.get("args"),
                                token_status=tracker.status_summary(),
                            )
                    elif msg.content:
                        # No tool calls on this AIMessage => this is the
                        # agent's final answer for this turn.
                        full_messages.extend(new_messages)
                        yield AgentExecutionEvent(
                            kind="final_answer",
                            content=str(msg.content),
                            token_status=tracker.status_summary(),
                        )
                        yield AgentExecutionEvent(
                            kind="turn_complete",
                            terminated_reason="completed",
                            final_answer=str(msg.content),
                            messages=full_messages,
                            token_status=tracker.status_summary(),
                        )
                        return

                elif isinstance(msg, ToolMessage):
                    yield AgentExecutionEvent(
                        kind="tool_result",
                        content=str(msg.content),
                        tool_name=getattr(msg, "name", None),
                        token_status=tracker.status_summary(),
                    )

        # No final answer yet this step (e.g. a tool just executed) — fold
        # the new messages into the canonical history and loop again.
        full_messages.extend(new_messages)