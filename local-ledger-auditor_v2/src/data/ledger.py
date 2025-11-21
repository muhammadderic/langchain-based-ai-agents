"""Local session-scoped DuckDB ledger manager for normalized transaction data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import duckdb
import pandas as pd

from src.config import CANONICAL_LEDGER_TABLE
from src.data.normalization import CANONICAL_COLUMNS
from src.utils.logging import sanitize_text


class LedgerError(Exception):
    """Raised when registering data or executing bounded queries against the ledger fails."""


@dataclass(frozen=True)
class ColumnSchemaInfo:
    """Metadata describing a column in the canonical ledger table."""

    name: str
    duckdb_type: str
    nullable: bool = True


@dataclass(frozen=True)
class BoundedQueryResult:
    """Bounded tabular result returned by executing a read-only SQL query."""

    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_count: int
    was_truncated: bool
    truncation_reason: str | None = None


_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_table_name(table_name: str) -> str:
    if not _IDENTIFIER_RE.match(table_name):
        raise LedgerError(f"Invalid canonical table identifier '{table_name}'.")
    return table_name


class DuckDBLedgerManager:
    """Manages an isolated local DuckDB connection over a normalized transaction DataFrame."""

    def __init__(
        self,
        table_name: str = CANONICAL_LEDGER_TABLE,
        default_timeout_ms: int = 5_000,) -> None:
        self._table_name = _validate_table_name(table_name)
        self._default_timeout_ms = max(100, int(default_timeout_ms))
        self._conn: duckdb.DuckDBPyConnection | None = None
        self._registered_df: pd.DataFrame | None = None
        self._row_count: int = 0
        self._open_connection()

    @property
    def table_name(self) -> str:
        """Name of the single canonical ledger table in DuckDB."""
        return self._table_name

    @property
    def is_loaded(self) -> bool:
        """Return True when a non-empty normalized ledger is registered."""
        return self._conn is not None and self._registered_df is not None and self._row_count > 0

    @property
    def row_count(self) -> int:
        """Number of rows currently registered in the canonical ledger table."""
        return self._row_count

    def _open_connection(self) -> None:
        """Create a fresh in-memory DuckDB connection and apply timeout settings if supported."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

        conn = duckdb.connect(database=":memory:")
        self._apply_timeout_pragma(conn, self._default_timeout_ms)
        self._conn = conn

    def _apply_timeout_pragma(
        self,
        conn: duckdb.DuckDBPyConnection,
        timeout_ms: int,) -> None:
        """Best-effort DuckDB statement timeout configuration across DuckDB versions."""
        safe_ms = max(100, int(timeout_ms))
        try:
            conn.execute(f"SET statement_timeout = '{safe_ms}ms';")
        except Exception:
            # Older or newer DuckDB builds may omit or name statement_timeout differently;
            # callers also apply row/character bounds and guard execution.
            pass

    def register_dataframe(self, df: pd.DataFrame) -> int:
        """Validate and materialize a normalized DataFrame into the canonical DuckDB table."""
        if df is None or df.empty:
            raise LedgerError("Cannot register an empty DataFrame into the DuckDB ledger.")

        missing_cols = [col for col in CANONICAL_COLUMNS if col not in df.columns]
        if missing_cols:
            raise LedgerError(
                f"DataFrame is missing required canonical columns: {', '.join(missing_cols)}."
            )

        if self._conn is None:
            self._open_connection()
        assert self._conn is not None

        # Copy and order canonical columns cleanly so DuckDB materializes a stable table.
        working_df = df[list(CANONICAL_COLUMNS)].copy()
        working_df["txn_date"] = working_df["txn_date"].astype(str)
        working_df["merchant"] = working_df["merchant"].astype(str)
        working_df["description"] = working_df["description"].astype(str)
        working_df["amount"] = pd.to_numeric(working_df["amount"], errors="raise").astype(float)
        working_df["currency"] = working_df["currency"].astype(str)
        working_df["direction"] = working_df["direction"].astype(str)
        working_df["category"] = working_df["category"].astype(str)
        working_df["is_transfer"] = working_df["is_transfer"].astype(bool)
        working_df["is_refund"] = working_df["is_refund"].astype(bool)
        working_df["is_duplicate_candidate"] = working_df["is_duplicate_candidate"].astype(bool)

        temp_view_name = f"_{self._table_name}_staging_view"
        try:
            self._conn.register(temp_view_name, working_df)
            self._conn.execute(
                f"CREATE OR REPLACE TABLE {self._table_name} AS SELECT * FROM {temp_view_name};"
            )
            self._conn.unregister(temp_view_name)
        except Exception as exc:
            raise LedgerError(
                f"Failed to register normalized transactions in DuckDB: {sanitize_text(str(exc))}"
            ) from exc

        self._registered_df = working_df
        self._row_count = len(working_df)
        return self._row_count

    def get_schema(self) -> list[ColumnSchemaInfo]:
        """Return column names and DuckDB types for the canonical ledger table."""
        if not self.is_loaded or self._conn is None:
            return []

        try:
            rows = self._conn.execute(f"DESCRIBE {self._table_name};").fetchall()
        except Exception as exc:
            raise LedgerError(
                f"Failed to inspect schema for '{self._table_name}': {sanitize_text(str(exc))}"
            ) from exc

        schema: list[ColumnSchemaInfo] = []
        for row in rows:
            col_name = str(row[0]) if len(row) > 0 else ""
            col_type = str(row[1]) if len(row) > 1 else "VARCHAR"
            null_flag = str(row[2]).upper() if len(row) > 2 else "YES"
            if col_name:
                schema.append(
                    ColumnSchemaInfo(
                        name=col_name,
                        duckdb_type=col_type,
                        nullable=(null_flag != "NO"),
                    )
                )
        return schema

    def schema_prompt_text(self) -> str:
        """Format the canonical table schema concisely for tool/agent instructions."""
        cols = self.get_schema()
        if not cols:
            return f"Table `{self._table_name}` is not loaded yet."
        col_lines = [f"- `{c.name}` ({c.duckdb_type})" for c in cols]
        return f"Table `{self._table_name}` ({self._row_count} rows):\n" + "\n".join(col_lines)

    def execute_bounded_query(
        self,
        sql: str,
        *,
        max_rows: int = 50,
        max_chars: int = 6_000,
        timeout_ms: int | None = None,) -> BoundedQueryResult:
        """Execute a SQL query against the registered table with row and character caps."""
        if not self.is_loaded or self._conn is None:
            raise LedgerError("No transaction ledger is currently loaded into DuckDB.")

        query_text = (sql or "").strip()
        if not query_text:
            raise LedgerError("SQL query cannot be empty.")

        effective_max_rows = max(1, int(max_rows))
        effective_max_chars = max(100, int(max_chars))

        if timeout_ms is not None:
            self._apply_timeout_pragma(self._conn, timeout_ms)

        try:
            rel = self._conn.execute(query_text)
            col_names = [str(desc[0]) for desc in (rel.description or [])]
            # Fetch one extra row beyond effective_max_rows to detect row truncation accurately.
            fetched = rel.fetchmany(effective_max_rows + 1)
        except Exception as exc:
            raise LedgerError(
                f"DuckDB query execution failed: {sanitize_text(str(exc))}"
            ) from exc
        finally:
            if timeout_ms is not None:
                self._apply_timeout_pragma(self._conn, self._default_timeout_ms)

        row_truncated = len(fetched) > effective_max_rows
        bounded_rows = [tuple(r) for r in fetched[:effective_max_rows]]

        # Enforce character budget across serialized row representation.
        kept_rows: list[tuple[Any, ...]] = []
        char_truncated = False
        running_chars = len(", ".join(col_names))

        for r in bounded_rows:
            row_repr_len = len(str(r)) + 2
            if running_chars + row_repr_len > effective_max_chars and kept_rows:
                char_truncated = True
                break
            kept_rows.append(r)
            running_chars += row_repr_len

        was_truncated = row_truncated or char_truncated
        reasons: list[str] = []
        if row_truncated:
            reasons.append(f"row limit ({effective_max_rows})")
        if char_truncated:
            reasons.append(f"character limit ({effective_max_chars})")

        return BoundedQueryResult(
            columns=col_names,
            rows=kept_rows,
            row_count=len(kept_rows),
            was_truncated=was_truncated,
            truncation_reason=f"Truncated at {' and '.join(reasons)}." if reasons else None,
        )

    def reset_ledger(self) -> None:
        """Clear registered ledger data and reinitialize a fresh in-memory DuckDB connection."""
        self._registered_df = None
        self._row_count = 0
        self._open_connection()

    def close(self) -> None:
        """Close the DuckDB connection and release session ledger state."""
        self._registered_df = None
        self._row_count = 0
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None