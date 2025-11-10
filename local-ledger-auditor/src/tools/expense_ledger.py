"""
The application's single project-specific LangChain tool: query_expense_ledger.

Responsibilities (and only these):
- Wrap a DuckDBLedger (Step 5) as exactly one @tool the agent can call.
- Pass the model's SQL straight through the ledger's existing safety checks
  (read-only enforcement, bounded rows, execution timeout) — this module
  adds NO new SQL-safety logic of its own, it only adapts Step 5's
  guarantees to the shape LangChain tool-calling expects.
- Return structured, bounded, JSON-serializable results (or structured
  errors) so the agent can investigate iteratively without crashing on a
  bad query.

Agent construction, system prompts, and model wiring are Step 8's job, not
this module's.
"""

from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from src.data.ledger import (
    DuckDBLedger,
    LedgerError,
    QueryExecutionError,
    QueryTimeoutError,
    UnsafeQueryError,
)

# --------------------------------------------------------------------------
# Tool input schema
# --------------------------------------------------------------------------

class ExpenseLedgerQueryInput(BaseModel):
    """Arguments the model must supply when calling query_expense_ledger."""

    sql_query: str = Field(
        description=(
            "A single read-only DuckDB SQL query (SELECT / WITH / VALUES only). "
            "No semicolons, no writes, no schema changes, no filesystem or "
            "extension functions. Query the 'valid_transactions' view for "
            "financial analysis, or 'transactions' only when you specifically "
            "need to see rows that failed import validation."
        )
    )


# --------------------------------------------------------------------------
# Static investigation guidance appended to every tool description.
# This teaches the model HOW to use the single tool iteratively, since there
# is no second tool to hand it pre-built aggregations.
# --------------------------------------------------------------------------

_INVESTIGATION_GUIDANCE = """
Usage guidance for multi-step financial investigation:
- Always use SQL aggregation (SUM, COUNT, AVG, GROUP BY) for totals and
  comparisons. Never attempt arithmetic yourself on raw row lists — let
  DuckDB compute it deterministically.
- For "why did spending change" questions: first query monthly or weekly
  totals to find the outlier period, THEN query category/merchant-level
  breakdowns for that specific period, THEN inspect individual transactions
  if a specific merchant needs explaining. Do not guess an explanation
  without having queried for it.
- For recurring-payment or duplicate-subscription questions: group by
  merchant (and/or similar amount) and look for multiple occurrences with
  regular intervals or identical amounts. Always label these as CANDIDATES
  for the user to review, never as confirmed duplicates.
- Prefer the 'valid_transactions' view. Only query 'transactions' directly
  if you need to check rows that failed validation (is_valid = FALSE).
- Each call returns at most a bounded number of rows; if 'truncated' is
  true, narrow your query (add filters, aggregate further) rather than
  assuming you've seen all matching rows.
""".strip()


def _format_result_payload(ledger_result) -> dict:
    """Convert a Step 5 QueryResult into a compact, model-friendly structure."""
    return {
        "success": True,
        "columns": ledger_result.columns,
        "rows": [
            dict(zip(ledger_result.columns, row)) for row in ledger_result.rows
        ],
        "row_count": ledger_result.row_count,
        "truncated": ledger_result.truncated,
        "execution_ms": ledger_result.execution_ms,
        "warnings": ledger_result.warnings,
    }


def _format_error_payload(error: Exception) -> dict:
    """
    Convert a rejected/failed query into a structured error the model can
    react to (e.g. rewrite the query) instead of a raised exception that
    would break the agent loop.
    """
    return {
        "success": False,
        "error_type": type(error).__name__,
        "error": str(error),
    }


# --------------------------------------------------------------------------
# Tool factory — exactly one tool, bound to one session's ledger
# --------------------------------------------------------------------------

def create_expense_ledger_tool(ledger: DuckDBLedger) -> BaseTool:
    """
    Build the single `query_expense_ledger` tool bound to a specific
    DuckDBLedger instance (one per Streamlit session, created after the
    user's file is ingested and normalized in Steps 3-5).

    This factory pattern exists ONLY to bind each session's own ledger —
    it does not introduce a second tool. Step 8 calls this once per agent
    construction and registers the single returned tool.
    """

    @tool(
        "query_expense_ledger",
        args_schema=ExpenseLedgerQueryInput,
        description=(
            "Run a read-only analytical SQL query against the user's local "
            "transaction ledger to investigate spending, categories, "
            "merchants, and recurring payments. This is the ONLY way to "
            "retrieve financial data — never estimate numbers without "
            "querying first.\n\n"
            f"{ledger.schema_summary()}\n\n"
            f"{_INVESTIGATION_GUIDANCE}"
        ),
    )
    def query_expense_ledger(sql_query: str) -> str:
        try:
            result = ledger.execute_query(sql_query)
            payload = _format_result_payload(result)
        except (UnsafeQueryError, QueryTimeoutError, QueryExecutionError, LedgerError) as exc:
            payload = _format_error_payload(exc)

        # Compact JSON (no extra indentation) to keep token usage down —
        # directly relevant to Step 7's budget enforcement.
        return json.dumps(payload, default=str, separators=(",", ":"))

    return query_expense_ledger