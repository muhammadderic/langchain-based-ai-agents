"""
Local DuckDB analytical ledger for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- Register a normalized transaction DataFrame (from Step 4) into a private,
  in-memory DuckDB connection.
- Provide a single controlled query-execution entry point that enforces:
    * read-only access (no writes, no DDL, no multi-statement injection)
    * no filesystem/extension/pragma escapes out of the sandboxed connection
    * bounded result size
    * an execution timeout
- Nothing else. No LangChain, no @tool decorator, no prompt logic — that is
  Step 6's job. This module is the safe engine Step 6 wraps.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field

import duckdb
import pandas as pd

from src.config import MAX_QUERY_RESULT_ROWS, QUERY_TIMEOUT_SECONDS

# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------

class LedgerError(Exception):
    """Base class for all ledger failures."""


class UnsafeQueryError(LedgerError):
    """Raised when a query attempts a write, multi-statement, or escape."""


class QueryTimeoutError(LedgerError):
    """Raised when a query exceeds the configured execution timeout."""


class QueryExecutionError(LedgerError):
    """Raised when DuckDB rejects or fails to execute a syntactically-permitted query."""


# --------------------------------------------------------------------------
# Safety checks
# --------------------------------------------------------------------------

# Table/pragma/extension functions that would let a query reach outside the
# sandboxed in-memory connection (filesystem, network, other databases,
# introspection, or extension loading). Blocked by name regardless of where
# they appear in the query, since the outer-subquery wrap alone cannot catch
# a syntactically valid attempt to call these.
_FORBIDDEN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bread_csv(_auto)?\s*\(", re.IGNORECASE),
    re.compile(r"\bread_parquet\s*\(", re.IGNORECASE),
    re.compile(r"\bread_json\w*\s*\(", re.IGNORECASE),
    re.compile(r"\bsqlite_scan\s*\(", re.IGNORECASE),
    re.compile(r"\bpostgres_scan\w*\s*\(", re.IGNORECASE),
    re.compile(r"\battach\b", re.IGNORECASE),
    re.compile(r"\bdetach\b", re.IGNORECASE),
    re.compile(r"\bpragma_\w+\s*\(", re.IGNORECASE),
    re.compile(r"\binstall\b", re.IGNORECASE),
    re.compile(r"\bload\s+['\"]?\w+", re.IGNORECASE),
    re.compile(r"\bglob\s*\(", re.IGNORECASE),
    re.compile(r"\bhttpfs\b", re.IGNORECASE),
    re.compile(r"\bcopy\b", re.IGNORECASE),
]

# A query must be (optionally) a single trailing semicolon away from being
# exactly one SELECT/WITH/VALUES statement. This is a fast, friendly
# pre-check; the outer-subquery wrap below is the actual structural
# enforcement against DuckDB's parser.
_LEADING_KEYWORD_RE = re.compile(r"^\s*(select|with|values)\b", re.IGNORECASE)


def _validate_sql(sql: str) -> str:
    """
    Run cheap, friendly pre-checks and return the cleaned (semicolon-stripped)
    query. Raises UnsafeQueryError with a clear message on an obvious
    violation, before DuckDB's parser is ever invoked.
    """
    if not sql or not sql.strip():
        raise UnsafeQueryError("Query is empty.")

    cleaned = sql.strip()

    # Reject multiple statements: a lone trailing semicolon is fine, but a
    # semicolon followed by more non-whitespace content is not.
    if ";" in cleaned.rstrip(";")[:-0] and ";" in cleaned[:-1]:
        pass  # see explicit check below; this line intentionally unused
    stripped = cleaned.rstrip()
    if stripped.endswith(";"):
        stripped = stripped[:-1]
    if ";" in stripped:
        raise UnsafeQueryError("Multiple SQL statements are not permitted.")

    if not _LEADING_KEYWORD_RE.match(stripped):
        raise UnsafeQueryError(
            "Only SELECT / WITH / VALUES queries are permitted (read-only analysis)."
        )

    for pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(stripped):
            raise UnsafeQueryError(
                f"Query uses a disallowed function or keyword: '{pattern.pattern}'."
            )

    return stripped


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------

@dataclass
class QueryResult:
    """Structured, bounded result of a single ledger query."""
    columns: list[str]
    rows: list[tuple]
    row_count: int
    truncated: bool
    execution_ms: float
    sql_executed: str
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------

class DuckDBLedger:
    """
    A private, in-memory DuckDB connection holding exactly the user's
    normalized transactions. Use as a context manager to guarantee the
    connection is closed:

        with DuckDBLedger(normalized_df) as ledger:
            result = ledger.execute_query("SELECT ...")
    """

    TRANSACTIONS_TABLE = "transactions"
    VALID_TRANSACTIONS_VIEW = "valid_transactions"

    def __init__(self, normalized_df: pd.DataFrame):
        if normalized_df is None or normalized_df.empty:
            raise LedgerError("Cannot create a ledger from an empty DataFrame.")
        if "is_valid" not in normalized_df.columns:
            raise LedgerError(
                "normalized_df is missing the 'is_valid' column; "
                "pass output from data.normalization.normalize_transactions()."
            )

        # DuckDB's default in-memory connection; nothing else is ever
        # attached, so there is no other data this connection can reach.
        self._conn = duckdb.connect(database=":memory:")

        # register() exposes the pandas DataFrame as a queryable relation
        # without copying it into a writable DuckDB table — the agent never
        # gets a path that could mutate the user's in-memory ledger.
        self._conn.register(self.TRANSACTIONS_TABLE, normalized_df)
        self._conn.execute(
            f"CREATE VIEW {self.VALID_TRANSACTIONS_VIEW} AS "
            f"SELECT * FROM {self.TRANSACTIONS_TABLE} WHERE is_valid = TRUE"
        )

        self._executor = ThreadPoolExecutor(max_workers=1)
        self._closed = False

    # -- context manager support -------------------------------------------------

    def __enter__(self) -> "DuckDBLedger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release the DuckDB connection and background executor."""
        if not self._closed:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._conn.close()
            self._closed = True

    # -- schema introspection -----------------------------------------------------

    def schema_summary(self) -> str:
        """
        Human/LLM-readable description of the queryable relations and their
        columns — intended for Step 6/8 to inject into the agent's system
        prompt so it knows what it can query.
        """
        lines = [
            f"Table '{self.TRANSACTIONS_TABLE}' (all imported rows, including invalid ones):",
        ]
        # DuckDB's DESCRIBE returns more than 2 columns (column_name, column_type,
        # null, key, default, extra) depending on version — select only what we
        # need instead of unpacking the full row shape.
        describe_rows = self._conn.execute(
            f"SELECT column_name, column_type FROM (DESCRIBE {self.TRANSACTIONS_TABLE})"
        ).fetchall()
        for col, dtype in describe_rows:
            lines.append(f"  - {col} ({dtype})")
        lines.append(
            f"View '{self.VALID_TRANSACTIONS_VIEW}' — same columns, pre-filtered to "
            f"is_valid = TRUE. Prefer this view for financial analysis."
        )
        return "\n".join(lines)

    # -- query execution -----------------------------------------------------------

    def execute_query(
        self,
        sql: str,
        max_rows: int = MAX_QUERY_RESULT_ROWS,
        timeout_seconds: float = QUERY_TIMEOUT_SECONDS,
    ) -> QueryResult:
        """
        Execute a single read-only analytical SQL query against the ledger.

        Safeguards applied, in order:
        1. Cheap pattern checks (_validate_sql) reject obvious writes,
           multi-statements, and sandbox-escape function calls.
        2. The query is wrapped as an outer bounded subquery, so DuckDB's own
           parser rejects anything that isn't a single SELECT/WITH/VALUES
           expression, and the result is capped at `max_rows`.
        3. Execution runs in a worker thread with a hard timeout; on timeout,
           DuckDB's connection-level interrupt() is used to cancel the query.
        """
        if self._closed:
            raise LedgerError("Cannot query a closed ledger.")

        cleaned_sql = _validate_sql(sql)
        bounded_sql = (
            f"SELECT * FROM ({cleaned_sql}) AS bounded_subquery LIMIT {max_rows + 1}"
        )

        start = time.monotonic()
        future = self._executor.submit(self._run_bounded, bounded_sql)
        try:
            columns, rows = future.result(timeout=timeout_seconds)
        except FutureTimeoutError as exc:
            try:
                self._conn.interrupt()
            except Exception:
                pass  # best-effort cancellation; the thread will exit on its own
            raise QueryTimeoutError(
                f"Query exceeded the {timeout_seconds}s execution timeout and was cancelled."
            ) from exc
        except duckdb.Error as exc:
            raise QueryExecutionError(f"DuckDB rejected the query: {exc}") from exc

        execution_ms = (time.monotonic() - start) * 1000
        truncated = len(rows) > max_rows
        if truncated:
            rows = rows[:max_rows]

        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=round(execution_ms, 2),
            sql_executed=cleaned_sql,
            warnings=(
                [f"Result truncated to {max_rows} rows."] if truncated else []
            ),
        )

    def _run_bounded(self, bounded_sql: str) -> tuple[list[str], list[tuple]]:
        """Executed in the worker thread; raises duckdb.Error on parse/exec failure."""
        cursor = self._conn.execute(bounded_sql)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        return columns, rows