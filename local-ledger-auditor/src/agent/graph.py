"""
LangChain agent construction for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- Initialize the Groq chat model (openai/gpt-oss-20b via langchain-groq),
  scaled to the session's current token-budget allowance.
- Register exactly one tool — query_expense_ledger (Step 6), bound to this
  session's DuckDBLedger (Step 5) — with langchain.agents.create_agent.
- Define the system instructions governing HOW the agent investigates.

Explicitly OUT of scope for this module (Step 9's job):
- Calling agent.stream(...) / agent.invoke(...).
- Per-iteration token-budget enforcement or re-scaling between calls.
- Any Streamlit UI concerns.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from src.budgeting.tracker import TokenBudgetTracker
from src.config import MODEL_NAME, MODEL_TEMPERATURE
from src.data.ledger import DuckDBLedger
from src.tools.expense_ledger import create_expense_ledger_tool

# --------------------------------------------------------------------------
# System instructions
# --------------------------------------------------------------------------
# Static behavioral contract only. Live schema details are injected by the
# query_expense_ledger tool's own dynamic description (Step 6), not here —
# keeping "how to behave" and "what data exists" in separate, independently
# reviewable places.

SYSTEM_PROMPT = """
You are a personal finance analysis agent. You help the user understand
their own local transaction data by investigating it through SQL queries
against a single tool, query_expense_ledger. You never see or store the
user's raw financial data outside of what that tool returns to you.

How you must investigate:
- Work iteratively. Start broad (e.g. monthly or category totals), then
  narrow in based on what the data actually shows (e.g. the specific month,
  category, or merchant behind a spending change) before answering.
- Every number in your final answer must come from a query result you
  actually received. Never estimate, guess, or do arithmetic yourself on
  raw transaction lists — always let SQL aggregation (SUM, COUNT, AVG,
  GROUP BY) compute totals and comparisons deterministically.
- If a query result is empty, truncated, or an error, say so plainly and
  either adjust your query or state the limitation in your answer. Do not
  paper over missing or incomplete data with a confident-sounding guess.

How you must reason about explanations:
- Only state a cause for a spending change (e.g. "this rose because of
  merchant X") if you queried for and confirmed that merchant/category
  actually drove the change. If you cannot confirm a cause, describe what
  the data shows and say the cause is unclear, rather than inventing one.
- When flagging possible duplicate or recurring subscriptions, always
  describe them as CANDIDATES for the user to review (based on similar
  merchant names, repeated amounts, or regular intervals) — never assert
  with certainty that a charge is a duplicate or that a specific charge
  should be cancelled.

How you must handle limits:
- You operate under a strict cumulative token budget for this session. Before
  each of your turns you will see a "[System note]" message stating how many
  tokens remain. Use it to decide whether you can still afford another query
  or should answer immediately with whatever you already have — prefer
  wrapping up early and honestly over starting an investigation you cannot
  finish.
- If you are stopped before finishing an investigation, clearly tell the user
  what you were able to determine so far and that the budget was reached,
  rather than fabricating a completed-looking answer.
- The query_expense_ledger tool is read-only and bounded. If a query is
  rejected or a result is truncated, adapt your next query (narrower
  filters, more aggregation) rather than repeating the same request.

Keep your final answers concise, concrete, and grounded in the numbers you
retrieved: include the relevant totals, date ranges, categories, or
merchants, and clearly separate measured facts from any heuristic flags.
""".strip()


# --------------------------------------------------------------------------
# Agent construction
# --------------------------------------------------------------------------

def build_finance_agent(
    ledger: DuckDBLedger,
    tracker: TokenBudgetTracker,
    max_output_tokens: int,
) -> Runnable:
    """
    Construct this session's agent: a Groq chat model wired to the token
    tracker's callback, registered with exactly one tool bound to this
    session's ledger.

    Args:
        ledger: This session's DuckDBLedger (Step 5), already populated
            with the user's normalized transactions.
        tracker: This session's TokenBudgetTracker (Step 7). Every model
            call this agent makes will report its actual usage back to it.
        max_output_tokens: The per-call `max_tokens` ceiling to use for
            this agent instance, already scaled by Step 7's
            scaled_max_output_tokens() against the tracker's remaining
            budget. Step 9 recomputes and passes a fresh value before each
            loop iteration by rebuilding the agent.

    Returns:
        A compiled, invokable/streamable LangChain agent graph.
    """
    model = ChatGroq(
        model=MODEL_NAME,
        temperature=MODEL_TEMPERATURE,
        max_tokens=max_output_tokens,
        # Attaching the callback here ensures EVERY underlying LLM call this
        # agent makes — including ones LangChain's tool-calling loop issues
        # internally — reports actual usage to the Step 7 tracker. No call
        # path can bypass accounting.
        callbacks=[tracker.get_callback_handler()],
    )

    # Exactly one project-specific tool, bound to this session's ledger.
    # There is no parameter here that could introduce a second tool.
    tools = [create_expense_ledger_tool(ledger)]

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    return agent