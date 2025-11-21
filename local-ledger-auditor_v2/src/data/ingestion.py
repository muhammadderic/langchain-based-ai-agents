"""Local ingestion layer for bank CSV exports and SQLite transaction ledgers."""

from __future__ import annotations

import io
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote

import pandas as pd

from src.config import SUPPORTED_UPLOAD_EXTENSIONS
from src.utils.logging import sanitize_text


class IngestionError(Exception):
    """User-safe error raised when an input file or ledger cannot be ingested safely."""


@dataclass(frozen=True)
class IngestionResult:
    """Container for a raw ingested DataFrame, source metadata, and non-fatal warnings."""

    dataframe: pd.DataFrame
    source_name: str
    source_type: str  # "csv" | "sqlite"
    row_count: int
    column_names: list[str]
    selected_table: str | None = None
    available_tables: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


_SQLITE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


def validate_upload_metadata(
    source_name: str,
    size_bytes: int | None,
    max_upload_bytes: int,) -> str:
    """Validate file extension and byte size; return normalized lowercase extension."""
    clean_name = Path(source_name or "").name
    if not clean_name:
        raise IngestionError("No file name was provided for upload.")

    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        supported = ", ".join(SUPPORTED_UPLOAD_EXTENSIONS)
        raise IngestionError(
            f"Unsupported file format '{ext or 'none'}'. Supported formats are: {supported}."
        )

    if size_bytes is not None:
        if size_bytes <= 0:
            raise IngestionError("The uploaded file is empty (0 bytes).")
        if size_bytes > max_upload_bytes:
            max_mb = max(1, max_upload_bytes // (1024 * 1024))
            raise IngestionError(
                f"File exceeds the maximum allowed upload size of {max_mb} MB."
            )

    return ext


def _read_bytes_from_source(
    source: str | Path | bytes | bytearray | BinaryIO,
    max_upload_bytes: int,) -> tuple[bytes, str]:
    """Extract raw bytes and a safe display name from a path, bytes object, or file-like stream."""
    if isinstance(source, (str, Path)):
        path_obj = Path(source)
        safe_name = path_obj.name or "ledger"
        if not path_obj.exists() or not path_obj.is_file():
            raise IngestionError(f"Input file '{safe_name}' was not found.")
        size = path_obj.stat().st_size
        validate_upload_metadata(safe_name, size, max_upload_bytes)
        try:
            return path_obj.read_bytes(), safe_name
        except OSError as exc:
            raise IngestionError(f"Could not read local file '{safe_name}'.") from exc

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        validate_upload_metadata("uploaded_ledger.csv", len(data), max_upload_bytes)
        return data, "uploaded_ledger.csv"

    if hasattr(source, "read"):
        stream_name = getattr(source, "name", None) or "uploaded_ledger"
        size_attr = getattr(source, "size", None)
        if isinstance(size_attr, int):
            validate_upload_metadata(str(stream_name), size_attr, max_upload_bytes)
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            raw = source.read()
        except OSError as exc:
            raise IngestionError("Failed to read uploaded stream.") from exc

        if isinstance(raw, str):
            data = raw.encode("utf-8", errors="replace")
        elif isinstance(raw, (bytes, bytearray)):
            data = bytes(raw)
        else:
            raise IngestionError("Uploaded file stream returned unsupported data.")

        validate_upload_metadata(str(stream_name), len(data), max_upload_bytes)
        return data, Path(str(stream_name)).name

    raise IngestionError("Unsupported input source type.")


def _decode_csv_bytes(raw_bytes: bytes, warnings: list[str]) -> str:
    """Decode CSV bytes using UTF-8 (with BOM support) or a safe fallback encoding."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            if encoding not in ("utf-8-sig", "utf-8"):
                warnings.append(
                    f"CSV decoded using fallback encoding '{encoding}'; verify special characters."
                )
            return text
        except UnicodeDecodeError:
            continue

    warnings.append("CSV contained invalid byte sequences; replaced undecodable characters.")
    return raw_bytes.decode("utf-8", errors="replace")


def load_csv_ledger(
    source: str | Path | bytes | bytearray | BinaryIO,
    *,
    max_upload_bytes: int = 25 * 1024 * 1024,
    source_name_override: str | None = None,) -> IngestionResult:
    """Load a CSV bank export into a raw pandas DataFrame after size and format checks."""
    raw_bytes, detected_name = _read_bytes_from_source(source, max_upload_bytes)
    display_name = Path(source_name_override).name if source_name_override else detected_name
    ext = validate_upload_metadata(display_name, len(raw_bytes), max_upload_bytes)
    if ext != ".csv":
        raise IngestionError(f"Expected a .csv file for CSV ingestion, got '{ext}'.")

    warnings: list[str] = []
    decoded_text = _decode_csv_bytes(raw_bytes, warnings)
    if not decoded_text.strip():
        raise IngestionError("The CSV file contains no readable content.")

    try:
        df = pd.read_csv(
            io.StringIO(decoded_text),
            sep=None,
            engine="python",
            dtype=str,
            keep_default_na=False,
            skip_blank_lines=True,
        )
    except pd.errors.EmptyDataError as exc:
        raise IngestionError("The CSV file has no columns or rows to import.") from exc
    except pd.errors.ParserError as exc:
        raise IngestionError(
            f"Could not parse CSV structure: {sanitize_text(str(exc))}"
        ) from exc
    except Exception as exc:
        raise IngestionError(
            f"Unexpected error reading CSV: {sanitize_text(str(exc))}"
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise IngestionError("The CSV file contains no transaction rows.")

    cleaned_columns = [str(col).strip() for col in df.columns]
    if any(col == "" for col in cleaned_columns):
        warnings.append("One or more CSV columns had blank headers and were labeled.")
        cleaned_columns = [
            col if col else f"unnamed_col_{idx + 1}" for idx, col in enumerate(cleaned_columns)
        ]
    df.columns = cleaned_columns

    return IngestionResult(
        dataframe=df,
        source_name=display_name,
        source_type="csv",
        row_count=len(df),
        column_names=list(df.columns),
        warnings=warnings,
    )


def list_sqlite_tables(
    source: str | Path | bytes | bytearray | BinaryIO,
    *,
    max_upload_bytes: int = 25 * 1024 * 1024,
    source_name_override: str | None = None,) -> list[str]:
    """Return non-internal table names available in a local SQLite ledger."""
    result = _open_sqlite_and_list_tables(
        source,
        max_upload_bytes=max_upload_bytes,
        source_name_override=source_name_override,
    )
    return result


def _open_sqlite_connection(db_path: Path) -> sqlite3.Connection:
    """Open a local SQLite file in read-only mode using standard-library sqlite3."""
    resolved = db_path.resolve()
    quoted_path = quote(str(resolved), safe="/:")
    uri = f"file:{quoted_path}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as exc:
        raise IngestionError(
            f"Unable to open SQLite ledger '{db_path.name}': {sanitize_text(str(exc))}"
        ) from exc


def _query_tables_in_conn(conn: sqlite3.Connection) -> list[str]:
    """List user-created SQLite tables ordered by name."""
    try:
        cursor = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name ASC
            """
        )
        return [str(row["name"]) for row in cursor.fetchall()]
    except sqlite3.Error as exc:
        raise IngestionError(
            f"Failed to inspect tables in SQLite ledger: {sanitize_text(str(exc))}"
        ) from exc


def _open_sqlite_and_list_tables(
    source: str | Path | bytes | bytearray | BinaryIO,
    *,
    max_upload_bytes: int,
    source_name_override: str | None = None,) -> list[str]:
    """Validate SQLite source and list available tables without leaving temporary files behind."""
    raw_bytes, detected_name = _read_bytes_from_source(source, max_upload_bytes)
    display_name = Path(source_name_override).name if source_name_override else detected_name
    ext = validate_upload_metadata(display_name, len(raw_bytes), max_upload_bytes)
    if ext not in {".sqlite", ".sqlite3", ".db"}:
        raise IngestionError(f"Expected a SQLite database file, got '{ext}'.")

    if not raw_bytes.startswith(b"SQLite format 3\x00"):
        raise IngestionError(
            f"File '{display_name}' does not appear to be a valid SQLite 3 database."
        )

    # Use an in-memory SQLite database via deserialize when loading bytes/uploads so no extra
    # temp files are written to disk; if a filesystem path was given, open read-only directly.
    if isinstance(source, (str, Path)):
        conn = _open_sqlite_connection(Path(source))
        try:
            return _query_tables_in_conn(conn)
        finally:
            conn.close()

    conn = sqlite3.connect(":memory:")
    try:
        if not hasattr(conn, "deserialize"):
            raise IngestionError(
                "Uploaded SQLite bytes are not supported in this Python sqlite3 build; "
                "provide a local file path or export as CSV."
            )
        conn.deserialize(raw_bytes)
        return _query_tables_in_conn(conn)
    except sqlite3.Error as exc:
        raise IngestionError(
            f"Unable to read uploaded SQLite ledger '{display_name}': {sanitize_text(str(exc))}"
        ) from exc
    finally:
        conn.close()


def load_sqlite_ledger(
    source: str | Path | bytes | bytearray | BinaryIO,
    table_name: str | None = None,
    *,
    max_upload_bytes: int = 25 * 1024 * 1024,
    source_name_override: str | None = None,) -> IngestionResult:
    """Load a table from a SQLite ledger into a raw pandas DataFrame via sqlite3."""
    raw_bytes, detected_name = _read_bytes_from_source(source, max_upload_bytes)
    display_name = Path(source_name_override).name if source_name_override else detected_name
    ext = validate_upload_metadata(display_name, len(raw_bytes), max_upload_bytes)
    if ext not in {".sqlite", ".sqlite3", ".db"}:
        raise IngestionError(f"Expected a SQLite database file, got '{ext}'.")

    if not raw_bytes.startswith(b"SQLite format 3\x00"):
        raise IngestionError(
            f"File '{display_name}' does not appear to be a valid SQLite 3 database."
        )

    warnings: list[str] = []
    conn: sqlite3.Connection | None = None
    try:
        if isinstance(source, (str, Path)):
            conn = _open_sqlite_connection(Path(source))
        else:
            conn = sqlite3.connect(":memory:")
            if not hasattr(conn, "deserialize"):
                raise IngestionError(
                    "Uploaded SQLite bytes are not supported in this Python sqlite3 build; "
                    "provide a local file path or export as CSV."
                )
            conn.deserialize(raw_bytes)

        tables = _query_tables_in_conn(conn)
        if not tables:
            raise IngestionError(
                f"SQLite ledger '{display_name}' contains no user tables."
            )

        chosen_table = table_name.strip() if isinstance(table_name, str) and table_name.strip() else None
        if chosen_table is None:
            if len(tables) == 1:
                chosen_table = tables[0]
            else:
                raise IngestionError(
                    f"Multiple tables found in '{display_name}' ({', '.join(tables)}). "
                    "Please specify which table to load."
                )
        elif chosen_table not in tables:
            raise IngestionError(
                f"Table '{chosen_table}' was not found in '{display_name}'. "
                f"Available tables: {', '.join(tables)}."
            )

        if not _SQLITE_IDENTIFIER_RE.match(chosen_table):
            raise IngestionError(f"Unsafe or invalid SQLite table identifier '{chosen_table}'.")

        quoted_table = f'"{chosen_table.replace(chr(34), chr(34) * 2)}"'
        try:
            df = pd.read_sql_query(f"SELECT * FROM {quoted_table}", conn)
        except Exception as exc:
            raise IngestionError(
                f"Failed to read table '{chosen_table}' from '{display_name}': "
                f"{sanitize_text(str(exc))}"
            ) from exc

        if df.empty or len(df.columns) == 0:
            raise IngestionError(
                f"Table '{chosen_table}' in '{display_name}' is empty (0 rows)."
            )

        if len(tables) > 1:
            warnings.append(
                f"Loaded table '{chosen_table}' from a database with {len(tables)} tables "
                f"({', '.join(tables)})."
            )

        return IngestionResult(
            dataframe=df,
            source_name=display_name,
            source_type="sqlite",
            row_count=len(df),
            column_names=[str(c) for c in df.columns],
            selected_table=chosen_table,
            available_tables=tables,
            warnings=warnings,
        )
    except IngestionError:
        raise
    except sqlite3.Error as exc:
        raise IngestionError(
            f"SQLite error while loading '{display_name}': {sanitize_text(str(exc))}"
        ) from exc
    finally:
        if conn is not None:
            conn.close()