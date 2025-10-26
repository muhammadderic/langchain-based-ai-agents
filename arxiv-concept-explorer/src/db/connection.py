"""SQLite connection management, schema bootstrap, and shared helpers."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import sqlite3
from typing import Iterator
from uuid import uuid4

from src.config import DB_PATH


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    """Generate a compact unique identifier."""
    return uuid4().hex


@contextmanager
def get_connection(db_path=DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with foreign keys and row access enabled."""
    target_path = str(db_path)
    if target_path != ":memory:":
        from pathlib import Path

        Path(target_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if target_path != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path=DB_PATH) -> None:
    """Initialize the database schema and indexes if they do not already exist."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        budget_tier TEXT NOT NULL DEFAULT '10K',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        user_query TEXT NOT NULL,
        budget_tier TEXT NOT NULL,
        budget_limit_tokens INTEGER NOT NULL DEFAULT 0,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        total_tokens INTEGER NOT NULL DEFAULT 0,
        iterations_used INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'running',
        stop_reason TEXT,
        final_answer TEXT,
        created_at TEXT NOT NULL,
        completed_at TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS tool_traces (
        id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        iteration_index INTEGER NOT NULL,
        tool_name TEXT NOT NULL,
        tool_input_json TEXT NOT NULL,
        tool_output_json TEXT NOT NULL,
        tokens_at_step INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS cached_papers (
        arxiv_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        authors_json TEXT NOT NULL,
        published_date TEXT,
        categories_json TEXT NOT NULL,
        abstract TEXT NOT NULL,
        abs_url TEXT,
        pdf_url TEXT,
        first_seen_run_id TEXT,
        last_seen_at TEXT NOT NULL,
        FOREIGN KEY (first_seen_run_id) REFERENCES runs(id) ON DELETE SET NULL
    );

    CREATE INDEX IF NOT EXISTS idx_runs_session_created
        ON runs(session_id, created_at DESC);

    CREATE INDEX IF NOT EXISTS idx_tool_traces_run_iter
        ON tool_traces(run_id, iteration_index ASC);

    CREATE INDEX IF NOT EXISTS idx_cached_papers_last_seen
        ON cached_papers(last_seen_at DESC);
    """
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)