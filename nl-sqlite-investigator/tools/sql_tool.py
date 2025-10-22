"""Single read-only SQLite investigation tool with error diagnostics and truncation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Iterator

from langchain_core.tools import tool

from agent.budget import TokenBudgetTracker, truncate_tool_output
from config import (
    BudgetPolicy,
    BudgetTier,
    DEFAULT_BUDGET_TIER_LABEL,
    build_readonly_sqlite_uri,
    get_budget_policy,
)

# Forbidden mutating / DDL / administrative SQL keywords when appearing outside
# string literals and comments.
_MUTATING_KEYWORDS: tuple[str, ...] = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "REINDEX",
)
_MUTATING_PATTERN = re.compile(
    r"\b(" + "|".join(_MUTATING_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)

# Default preview row cap per single query to keep tool outputs compact
DEFAULT_MAX_DISPLAY_ROWS: int = 50


@dataclass(frozen=True)
class SqlToolRuntimeContext:
    """Per-run read-only database path and output truncation limit."""

    db_path: Path
    max_tool_output_chars: int
    max_display_rows: int = DEFAULT_MAX_DISPLAY_ROWS


_ACTIVE_TOOL_CONTEXT: ContextVar[SqlToolRuntimeContext | None] = ContextVar(
    "active_sql_tool_context",
    default=None,
)


def set_sql_tool_context(
    db_path: str | Path,
    policy: BudgetPolicy | BudgetTier | str | None = None,
    budget_tracker: TokenBudgetTracker | None = None,
    max_display_rows: int = DEFAULT_MAX_DISPLAY_ROWS,) -> SqlToolRuntimeContext:
    """Bind the active database path and output truncation limit for the SQL tool."""
    resolved_path = Path(db_path).expanduser().resolve()
    if budget_tracker is not None:
        max_chars = budget_tracker.policy.max_tool_output_chars
    elif policy is not None:
        resolved_policy = (
            policy if isinstance(policy, BudgetPolicy) else get_budget_policy(policy)
        )
        max_chars = resolved_policy.max_tool_output_chars
    else:
        max_chars = get_budget_policy(DEFAULT_BUDGET_TIER_LABEL).max_tool_output_chars

    ctx = SqlToolRuntimeContext(
        db_path=resolved_path,
        max_tool_output_chars=max_chars,
        max_display_rows=max(1, max_display_rows),
    )
    _ACTIVE_TOOL_CONTEXT.set(ctx)
    return ctx


def get_sql_tool_context() -> SqlToolRuntimeContext | None:
    """Return the active SqlToolRuntimeContext if one has been configured."""
    return _ACTIVE_TOOL_CONTEXT.get()


@contextmanager
def sql_tool_session(
    db_path: str | Path,
    policy: BudgetPolicy | BudgetTier | str | None = None,
    budget_tracker: TokenBudgetTracker | None = None,
    max_display_rows: int = DEFAULT_MAX_DISPLAY_ROWS,) -> Iterator[SqlToolRuntimeContext]:
    """Temporarily bind SqlToolRuntimeContext for a single investigation run."""
    previous = _ACTIVE_TOOL_CONTEXT.get()
    ctx = set_sql_tool_context(
        db_path=db_path,
        policy=policy,
        budget_tracker=budget_tracker,
        max_display_rows=max_display_rows,
    )
    try:
        yield ctx
    finally:
        _ACTIVE_TOOL_CONTEXT.set(previous)


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Remove single/double-quoted literals and SQL comments before keyword checks."""
    # Matches: single-quoted strings ('...'), double-quoted identifiers ("..."),
    # line comments (--...\n), or block comments (/*...*/).
    token_pattern = re.compile(
        r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\r\n]*|/\*[\s\S]*?\*/"
    )
    return token_pattern.sub(" ", sql)


def _split_sql_statements(sql: str) -> list[str]:
    """Split SQL text on semicolons while respecting quoted strings and comments."""
    statements: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_single:
            buf.append(ch)
            if ch == "'" and nxt == "'":
                buf.append(nxt)
                i += 2
            elif ch == "'":
                in_single = False
                i += 1
            else:
                i += 1
            continue

        if in_double:
            buf.append(ch)
            if ch == '"' and nxt == '"':
                buf.append(nxt)
                i += 2
            elif ch == '"':
                in_double = False
                i += 1
            else:
                i += 1
            continue

        # Outside literals and comments
        if ch == "-" and nxt == "-":
            buf.append(ch + nxt)
            in_line_comment = True
            i += 2
        elif ch == "/" and nxt == "*":
            buf.append(ch + nxt)
            in_block_comment = True
            i += 2
        elif ch == "'":
            buf.append(ch)
            in_single = True
            i += 1
        elif ch == '"':
            buf.append(ch)
            in_double = True
            i += 1
        elif ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1

    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def validate_readonly_sql(sql: str) -> str | None:
    """Return an error diagnostic if SQL is empty, multi-statement, or mutating."""
    if not isinstance(sql, str) or not sql.strip():
        return (
            "Error: Empty SQL query. Provide a read-only SELECT or PRAGMA statement, "
            "or inspect tables via `SELECT name, sql FROM sqlite_master WHERE type='table'`."
        )

    statements = _split_sql_statements(sql)
    if len(statements) > 1:
        return (
            f"Error: Multiple SQL statements ({len(statements)}) are not allowed in one call. "
            "Submit a single read-only SELECT or PRAGMA statement."
        )

    stmt = statements[0]
    sanitized = _strip_sql_literals_and_comments(stmt)
    match = _MUTATING_PATTERN.search(sanitized)
    if match:
        keyword = match.group(1).upper()
        return (
            f"Error: Mutating SQL keyword '{keyword}' is blocked in read-only mode. "
            "Use SELECT or PRAGMA statements to inspect data and schema."
        )

    lead_match = re.match(r"^\s*([A-Za-z_]+)", sanitized)
    if lead_match:
        lead = lead_match.group(1).upper()
        if lead not in {"SELECT", "WITH", "PRAGMA", "EXPLAIN"}:
            return (
                f"Error: Statement starting with '{lead}' is not permitted. "
                "Use SELECT, WITH (CTE), or PRAGMA queries for read-only investigation."
            )

    return None


def _format_cell(value: object) -> str:
    """Format a single SQLite column value compactly."""
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<BLOB:{len(value)}B>"
    text = str(value).replace("\r\n", " ").replace("\n", " ")
    return text


def _format_rows(
    columns: list[str],
    rows: list[tuple[object, ...]],
    max_display_rows: int,) -> str:
    """Render query headers and rows compactly for LLM consumption."""
    if not columns and not rows:
        return "Query succeeded with 0 rows."

    if not rows:
        header_line = " | ".join(columns) if columns else "(no columns)"
        return f"Columns: {header_line}\nRows returned: 0"

    shown_rows = rows[:max_display_rows]
    total_fetched = len(rows)
    header = " | ".join(columns)
    lines = [header, "-" * min(len(header), 120)]
    for row in shown_rows:
        lines.append(" | ".join(_format_cell(cell) for cell in row))

    summary_parts = [f"Showing {len(shown_rows)} of {total_fetched} fetched row(s)"]
    if total_fetched >= max_display_rows:
        summary_parts.append(
            f"capped at display limit ({max_display_rows}); consider adding a narrower WHERE or LIMIT clause"
        )
    lines.append(f"[{' — '.join(summary_parts)}]")
    return "\n".join(lines)


def _build_sqlite_error_diagnostic(exc: sqlite3.Error, sql: str) -> str:
    """Translate a sqlite3.Error into an actionable self-correction message."""
    message = str(exc).strip() or exc.__class__.__name__
    lower = message.lower()
    hints: list[str] = []

    if "no such table" in lower:
        hints.append(
            "Check available tables with `SELECT name, sql FROM sqlite_master WHERE type='table'`."
        )
    elif "no such column" in lower:
        table_match = re.search(r"\bfrom\s+([A-Za-z_][\w$]*)", sql, flags=re.IGNORECASE)
        if table_match:
            hints.append(
                f"Inspect columns with `PRAGMA table_info({table_match.group(1)})`."
            )
        else:
            hints.append(
                "Inspect table columns using `PRAGMA table_info(<table_name>)`."
            )
    elif "ambiguous column name" in lower:
        hints.append("Qualify ambiguous column names with their table alias (e.g., `t.id`).")
    elif "syntax error" in lower or "near " in lower:
        hints.append(
            "Verify SQLite syntax (identifiers, quotes, JOIN/GROUP BY clauses) and retry."
        )
    elif "misuse" in lower or "authorization denied" in lower or "readonly" in lower:
        hints.append("Only read-only SELECT and PRAGMA queries are allowed on this connection.")

    if not hints:
        hints.append(
            "Verify table/column names via `sqlite_master` and `PRAGMA table_info(...)` and retry."
        )

    return f"SQLite Error ({exc.__class__.__name__}): {message}\nHint: {' '.join(hints)}"


def execute_readonly_sql_raw(sql: str, ctx: SqlToolRuntimeContext | None = None) -> str:
    """Execute read-only SQL against the active SQLite database and return truncated text."""
    active_ctx = ctx or get_sql_tool_context()
    if active_ctx is None:
        return (
            "Error: No active SQLite database context is configured. "
            "Bind a database path via `sql_tool_session(db_path, ...)` before querying."
        )

    validation_error = validate_readonly_sql(sql)
    if validation_error is not None:
        return truncate_tool_output(validation_error, active_ctx.max_tool_output_chars)

    try:
        uri = build_readonly_sqlite_uri(active_ctx.db_path)
    except (FileNotFoundError, ValueError) as exc:
        return truncate_tool_output(
            f"Error accessing SQLite file '{active_ctx.db_path}': {exc}",
            active_ctx.max_tool_output_chars,
        )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=10.0)
        cursor = conn.cursor()
        cursor.execute(sql)

        if cursor.description is not None:
            columns = [col_desc[0] for col_desc in cursor.description]
            rows = cursor.fetchmany(active_ctx.max_display_rows + 1)
            truncated_rows = len(rows) > active_ctx.max_display_rows
            display_rows = rows[: active_ctx.max_display_rows]
            formatted = _format_rows(
                columns=columns,
                rows=display_rows,
                max_display_rows=active_ctx.max_display_rows,
            )
            if truncated_rows:
                formatted = formatted.replace(
                    f"capped at display limit ({active_ctx.max_display_rows})",
                    f"more rows exist beyond display limit ({active_ctx.max_display_rows})",
                )
        else:
            rowcount = cursor.rowcount if cursor.rowcount is not None else -1
            formatted = (
                f"Statement executed successfully (rowcount={rowcount})."
                if rowcount >= 0
                else "Statement executed successfully."
            )

        return truncate_tool_output(formatted, active_ctx.max_tool_output_chars)
    except sqlite3.Error as exc:
        diagnostic = _build_sqlite_error_diagnostic(exc, sql)
        return truncate_tool_output(diagnostic, active_ctx.max_tool_output_chars)
    finally:
        if conn is not None:
            conn.close()


@tool("execute_readonly_sql")
def execute_readonly_sql(sql_query: str) -> str:
    """Execute a single read-only SQLite SELECT or PRAGMA query against the target database.

    Use this tool first to inspect schema (`SELECT name, sql FROM sqlite_master WHERE type='table'`)
    and column definitions (`PRAGMA table_info(table_name)`), then run targeted read-only
    `SELECT` queries to answer the user's investigation question. Mutating statements
    (DROP, DELETE, UPDATE, INSERT, ALTER) are strictly blocked.
    """
    return execute_readonly_sql_raw(sql_query)