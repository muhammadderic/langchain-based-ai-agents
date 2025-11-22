"""Single read-only analytical tool (`query_expense_ledger`) for the finance agent."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langchain.tools import tool

from src.budgeting.limits import BudgetPolicy, get_budget_policy, truncate_text
from src.config import CANONICAL_LEDGER_TABLE
from src.data.ledger import DuckDBLedgerManager, LedgerError
from src.data.normalization import CANONICAL_COLUMNS
from src.utils.logging import sanitize_text

# Forbidden SQL keywords outside string literals that indicate mutation, DDL, or session/file control.
_FORBIDDEN_SQL_KEYWORDS: tuple[str, ...] = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "MERGE",
    "GRANT",
    "REVOKE",
    "ATTACH",
    "DETACH",
    "COPY",
    "EXPORT",
    "IMPORT",
    "PRAGMA",
    "VACUUM",
    "CALL",
    "EXEC",
    "EXECUTE",
    "SET",
    "RESET",
    "LOAD",
    "INSTALL",
)

_FORBIDDEN_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(_FORBIDDEN_SQL_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# Matches table-like positions after FROM, JOIN, INTO, UPDATE, TABLE, VIEW.
_TABLE_REF_RE = re.compile(
    r"\b(?:FROM|JOIN|INTO|UPDATE|TABLE|VIEW)\s+([`\"\[\]]?[A-Za-z_][A-Za-z0-9_$.]*[`\"\[\]]?)",
    re.IGNORECASE,
)

# Allowed leading keywords for read-only analytical queries.
_ALLOWED_START_RE = re.compile(r"^(SELECT|WITH)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SQLValidationResult:
    """Result of validating a read-only SQL query against the canonical ledger policy."""

    valid: bool
    normalized_sql: str
    error: str | None = None
    hint: str | None = None


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Replace single-quoted string literals and SQL comments with spaces for lexical checks."""
    out: list[str] = []
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]

        # Line comment `-- ...`
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            out.append("  ")
            i += 2
            while i < n and sql[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Block comment `/* ... */`
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                out.append(" ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue

        # Single-quoted string literal `'...'` with `''` escape handling
        if ch == "'":
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == "'" and i + 1 < n and sql[i + 1] == "'":
                    out.append("  ")
                    i += 2
                    continue
                if sql[i] == "'":
                    out.append(" ")
                    i += 1
                    break
                out.append(" ")
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _clean_identifier(raw_ident: str) -> str:
    """Strip surrounding SQL quotes/brackets and optional schema prefix to get base table name."""
    cleaned = raw_ident.strip().strip("`\"[]")
    if "." in cleaned:
        cleaned = cleaned.split(".")[-1].strip("`\"[]")
    return cleaned.lower()


def validate_readonly_sql(
    sql: str,
    *,
    allowed_table: str = CANONICAL_LEDGER_TABLE,) -> SQLValidationResult:
    """Ensure SQL is a single read-only SELECT/CTE query targeting only the canonical ledger table."""
    raw = (sql or "").strip()
    if not raw:
        return SQLValidationResult(
            valid=False,
            normalized_sql="",
            error="SQL query cannot be empty.",
            hint=f"Provide a read-only SELECT query against '{allowed_table}'.",
        )

    stripped_lexical = _strip_sql_literals_and_comments(raw).strip()
    if not stripped_lexical:
        return SQLValidationResult(
            valid=False,
            normalized_sql="",
            error="SQL query contains only comments or whitespace.",
            hint=f"Write a SELECT statement querying '{allowed_table}'.",
        )

    # Allow at most one trailing semicolon; reject multi-statement batches or mid-query semicolons.
    without_trailing_semi = stripped_lexical[:-1].strip() if stripped_lexical.endswith(";") else stripped_lexical
    if ";" in without_trailing_semi:
        return SQLValidationResult(
            valid=False,
            normalized_sql=raw,
            error="Multiple SQL statements or semicolons inside a query are not allowed.",
            hint="Submit a single SELECT or WITH query at a time.",
        )

    if not _ALLOWED_START_RE.match(without_trailing_semi):
        return SQLValidationResult(
            valid=False,
            normalized_sql=raw,
            error="Only read-only SELECT or WITH (CTE) queries are permitted.",
            hint=f"Start your query with SELECT or WITH and query '{allowed_table}'.",
        )

    forbidden_match = _FORBIDDEN_KEYWORD_RE.search(without_trailing_semi)
    if forbidden_match:
        keyword = forbidden_match.group(1).upper()
        return SQLValidationResult(
            valid=False,
            normalized_sql=raw,
            error=f"Forbidden SQL keyword '{keyword}' detected in read-only ledger tool.",
            hint="Use read-only analytical clauses (SELECT, FROM, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT).",
        )

    expected_table = allowed_table.lower()
    referenced_tables: list[str] = []
    for match in _TABLE_REF_RE.finditer(without_trailing_semi):
        ident = _clean_identifier(match.group(1))
        if ident:
            referenced_tables.append(ident)

    # Disallow referencing any table name other than the canonical ledger table.
    unknown_tables = [t for t in referenced_tables if t != expected_table]
    if unknown_tables:
        cols_hint = ", ".join(CANONICAL_COLUMNS)
        return SQLValidationResult(
            valid=False,
            normalized_sql=raw,
            error=(
                f"Query references unauthorized table(s): {', '.join(sorted(set(unknown_tables)))}. "
                f"Only '{allowed_table}' is permitted."
            ),
            hint=f"Query only '{allowed_table}' using columns: {cols_hint}.",
        )

    # Ensure queries that reference a table actually target the canonical ledger table.
    if referenced_tables and expected_table not in referenced_tables:
        return SQLValidationResult(
            valid=False,
            normalized_sql=raw,
            error=f"Query must target the '{allowed_table}' table.",
            hint=f"Include 'FROM {allowed_table}' in your SQL query.",
        )

    return SQLValidationResult(
        valid=True,
        normalized_sql=without_trailing_semi,
    )


def _format_tool_payload(payload: dict[str, Any], policy: BudgetPolicy) -> str:
    """Serialize structured tool result to JSON and enforce the tier's tool-result character limit."""
    raw_json = json.dumps(payload, default=str)
    bounded_json, was_clipped = truncate_text(raw_json, policy.max_tool_result_chars)
    if not was_clipped:
        return bounded_json

    # If serialization exceeded max_tool_result_chars, return a compact clipped envelope.
    fallback = {
        "ok": payload.get("ok", True),
        "columns": payload.get("columns", []),
        "rows": payload.get("rows", [])[: max(1, min(5, policy.max_tool_rows))],
        "row_count": payload.get("row_count", 0),
        "truncated": True,
        "truncation_reason": (
            f"JSON output exceeded budget cap ({policy.max_tool_result_chars} chars); "
            "narrow your SELECT columns, filters, or GROUP BY aggregation."
        ),
        "empty": payload.get("empty", False),
    }
    clipped_fallback, _ = truncate_text(json.dumps(fallback, default=str), policy.max_tool_result_chars)
    return clipped_fallback


def run_ledger_query(
    sql: str,
    ledger: DuckDBLedgerManager,
    policy: BudgetPolicy,) -> str:
    """Validate and run a read-only SQL query against `ledger`, returning bounded JSON."""
    if not ledger.is_loaded:
        return _format_tool_payload(
            {
                "ok": False,
                "error": "No transaction ledger is loaded in the active session.",
                "hint": "Ask the user to upload a supported CSV or SQLite ledger before querying.",
                "empty": True,
                "truncated": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
            },
            policy,
        )

    validation = validate_readonly_sql(sql, allowed_table=ledger.table_name)
    if not validation.valid:
        return _format_tool_payload(
            {
                "ok": False,
                "error": validation.error,
                "hint": validation.hint,
                "empty": True,
                "truncated": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
            },
            policy,
        )

    try:
        result = ledger.execute_bounded_query(
            validation.normalized_sql,
            max_rows=policy.max_tool_rows,
            max_chars=policy.max_tool_result_chars,
        )
    except LedgerError as exc:
        safe_msg = sanitize_text(str(exc))
        return _format_tool_payload(
            {
                "ok": False,
                "error": safe_msg,
                "hint": (
                    f"Check column names ({', '.join(CANONICAL_COLUMNS)}) and DuckDB SQL syntax "
                    f"against table '{ledger.table_name}'."
                ),
                "empty": True,
                "truncated": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
            },
            policy,
        )

    is_empty = result.row_count == 0
    payload: dict[str, Any] = {
        "ok": True,
        "table": ledger.table_name,
        "budget_tier": policy.tier,
        "columns": result.columns,
        "rows": [list(r) for r in result.rows],
        "row_count": result.row_count,
        "max_rows_allowed": policy.max_tool_rows,
        "truncated": result.was_truncated,
        "truncation_reason": result.truncation_reason,
        "empty": is_empty,
    }
    if is_empty:
        payload["hint"] = (
            "Query returned 0 rows. Broaden date ranges, check case-insensitive merchant/category "
            "filters (ILIKE / LOWER), or inspect distinct categories/months first."
        )

    return _format_tool_payload(payload, policy)


def build_query_expense_ledger_tool(
    ledger: DuckDBLedgerManager,
    policy: BudgetPolicy | None = None,):
    """Create the single `query_expense_ledger` LangChain tool bound to a ledger and budget policy."""
    active_policy = policy or get_budget_policy("10K")

    @tool
    def query_expense_ledger(sql: str) -> str:
        """Execute a single read-only DuckDB SQL SELECT query on the normalized `transactions` table.

        Use this tool to compute deterministic aggregations, monthly/category totals, merchant
        breakdowns, recurring/duplicate candidates, or filtered transaction samples. Never write
        INSERT/UPDATE/DELETE/DDL or query tables other than `transactions`.
        """
        return run_ledger_query(sql=sql, ledger=ledger, policy=active_policy)

    return query_expense_ledger