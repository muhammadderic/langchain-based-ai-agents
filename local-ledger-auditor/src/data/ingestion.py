"""
Financial data ingestion for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- Accept a user-provided CSV or SQLite file path.
- Validate file type, size, and basic integrity BEFORE attempting to parse it.
- Load the raw tabular data with pandas (CSV) or sqlite3 (SQLite).
- Return the raw DataFrame plus structured metadata about the import.

Explicitly OUT of scope for this module (handled in Step 4 - normalization.py):
- Column renaming/mapping to the canonical transaction schema.
- Date parsing, sign conventions, currency normalization.
- Any AI / LLM involvement whatsoever.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import MAX_UPLOAD_FILE_SIZE_MB, SUPPORTED_UPLOAD_EXTENSIONS


# --------------------------------------------------------------------------
# Exceptions — specific subtypes so callers (UI, tests) can react precisely
# --------------------------------------------------------------------------

class IngestionError(Exception):
    """Base class for all data-ingestion failures."""


class UnsupportedFileTypeError(IngestionError):
    """Raised when the file extension isn't a supported format."""


class FileTooLargeError(IngestionError):
    """Raised when the file exceeds MAX_UPLOAD_FILE_SIZE_MB."""


class EmptyDatasetError(IngestionError):
    """Raised when the file parses successfully but contains zero data rows."""


class AmbiguousSQLiteSchemaError(IngestionError):
    """Raised when a SQLite file has zero or multiple candidate tables."""


# --------------------------------------------------------------------------
# Structured import result
# --------------------------------------------------------------------------

@dataclass
class IngestionResult:
    """
    The raw (not-yet-normalized) output of a successful ingestion.

    `dataframe` is intentionally untouched by normalization logic — Step 4
    consumes this as its input. `warnings` carries non-fatal observations
    (e.g. "SQLite table auto-selected") surfaced later in the Streamlit UI.
    """
    dataframe: pd.DataFrame
    source_type: str          # "csv" or "sqlite"
    source_table: str | None  # populated for sqlite, None for csv
    row_count: int
    column_count: int
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Pre-parse validation (cheap checks, run before touching file contents)
# --------------------------------------------------------------------------

def _validate_file(path: Path) -> None:
    """Validate extension and size before any parsing is attempted."""
    if not path.exists():
        raise IngestionError(f"File not found: {path}")

    if path.suffix.lower() not in SUPPORTED_UPLOAD_EXTENSIONS:
        supported = ", ".join(SUPPORTED_UPLOAD_EXTENSIONS)
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{path.suffix}'. Supported types: {supported}."
        )

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_FILE_SIZE_MB:
        raise FileTooLargeError(
            f"File is {size_mb:.1f} MB, which exceeds the "
            f"{MAX_UPLOAD_FILE_SIZE_MB} MB limit."
        )

    if path.stat().st_size == 0:
        raise EmptyDatasetError("File is empty (0 bytes).")


# --------------------------------------------------------------------------
# CSV loading
# --------------------------------------------------------------------------

def _load_csv(path: Path) -> IngestionResult:
    """Load a CSV file with pandas and perform basic integrity checks."""
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDatasetError("CSV file has no parsable columns or rows.") from exc
    except pd.errors.ParserError as exc:
        raise IngestionError(f"CSV file could not be parsed: {exc}") from exc

    warnings: list[str] = []

    if df.empty:
        raise EmptyDatasetError("CSV file contains headers but zero data rows.")

    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        warnings.append(f"Duplicate column names detected and will be deduplicated: {dupes}.")

    # Fully-empty rows are common in bank exports (trailing blank lines) —
    # drop them here as basic integrity cleanup, not schema normalization.
    pre_drop_rows = len(df)
    df = df.dropna(how="all").reset_index(drop=True)
    dropped = pre_drop_rows - len(df)
    if dropped > 0:
        warnings.append(f"Dropped {dropped} fully-empty row(s).")

    if df.empty:
        raise EmptyDatasetError("CSV file contains only empty rows after cleanup.")

    return IngestionResult(
        dataframe=df,
        source_type="csv",
        source_table=None,
        row_count=len(df),
        column_count=len(df.columns),
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# SQLite loading
# --------------------------------------------------------------------------

def _discover_user_tables(conn: sqlite3.Connection) -> list[str]:
    """
    Return user-created table names, excluding SQLite's internal catalogs
    (e.g. 'sqlite_sequence') which are never the user's transaction data.
    """
    cursor = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    )
    return [row[0] for row in cursor.fetchall()]


def _load_sqlite(path: Path, table_name: str | None = None) -> IngestionResult:
    """
    Load a SQLite ledger with the standard-library sqlite3 module, then read
    the selected table into pandas.

    If `table_name` is not provided, this auto-selects the single user table
    when exactly one exists, otherwise raises AmbiguousSQLiteSchemaError so
    the caller (Streamlit UI, in Step 10) can prompt the user to choose.
    """
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise IngestionError(f"Could not open SQLite file: {exc}") from exc

    warnings: list[str] = []
    try:
        candidate_tables = _discover_user_tables(conn)

        if table_name is None:
            if len(candidate_tables) == 0:
                raise AmbiguousSQLiteSchemaError(
                    "SQLite file contains no user tables to import."
                )
            if len(candidate_tables) > 1:
                raise AmbiguousSQLiteSchemaError(
                    f"SQLite file has multiple tables {candidate_tables}; "
                    "specify which one to import."
                )
            table_name = candidate_tables[0]
            warnings.append(f"Auto-selected the only available table: '{table_name}'.")
        elif table_name not in candidate_tables:
            raise IngestionError(
                f"Table '{table_name}' not found. Available tables: {candidate_tables}."
            )

        try:
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        except (pd.errors.DatabaseError, sqlite3.Error) as exc:
            raise IngestionError(f"Failed to read table '{table_name}': {exc}") from exc

    finally:
        conn.close()

    if df.empty:
        raise EmptyDatasetError(f"Table '{table_name}' contains zero rows.")

    return IngestionResult(
        dataframe=df,
        source_type="sqlite",
        source_table=table_name,
        row_count=len(df),
        column_count=len(df.columns),
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def load_financial_file(file_path: str | Path, sqlite_table: str | None = None) -> IngestionResult:
    """
    Load a user-provided financial file (CSV or SQLite) into an IngestionResult.

    This is the single public function Step 4 (normalization) and the
    Streamlit UI (Step 10) should call. No AI/LLM calls happen here or
    anywhere in this module.

    Args:
        file_path: Path to the uploaded/selected file.
        sqlite_table: Optional table name, used only for .sqlite/.db files
            when the user has already resolved an ambiguous-table prompt.

    Raises:
        IngestionError (or a subtype): on any validation or parsing failure.
    """
    path = Path(file_path)
    _validate_file(path)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _load_csv(path)
    elif suffix in (".sqlite", ".db"):
        return _load_sqlite(path, table_name=sqlite_table)
    else:
        # Unreachable given _validate_file, but kept for defensive clarity.
        raise UnsupportedFileTypeError(f"Unsupported file type '{suffix}'.")