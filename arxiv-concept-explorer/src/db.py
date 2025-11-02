"""SQLite persistence layer for sessions, agent runs, tool traces, and cached arXiv papers."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3
from typing import Any, Iterator
from uuid import uuid4

from src.config import DB_PATH, DEFAULT_BUDGET_TIER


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


def create_session(
    title: str | None = None,
    budget_tier: str = DEFAULT_BUDGET_TIER,
    session_id: str | None = None,
    db_path=DB_PATH,) -> dict[str, Any]:
    """Create a new research session and return its record."""
    init_db(db_path)
    sid = session_id or _new_id()
    now = _utc_now_iso()
    clean_title = (title or "Untitled Research Session").strip()[:120] or "Untitled Research Session"

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (id, title, budget_tier, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (sid, clean_title, budget_tier, now, now),
        )
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
    return dict(row) if row else {"id": sid, "title": clean_title, "budget_tier": budget_tier}


def touch_session(
    session_id: str,
    budget_tier: str | None = None,
    title: str | None = None,
    db_path=DB_PATH,) -> None:
    """Update a session's timestamp and optional title/budget tier."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        if title is not None and budget_tier is not None:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, budget_tier = ?, updated_at = ?
                WHERE id = ?
                """,
                (title.strip()[:120], budget_tier, now, session_id),
            )
        elif budget_tier is not None:
            conn.execute(
                """
                UPDATE sessions
                SET budget_tier = ?, updated_at = ?
                WHERE id = ?
                """,
                (budget_tier, now, session_id),
            )
        elif title is not None:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (title.strip()[:120], now, session_id),
            )
        else:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )


def list_sessions(limit: int = 25, db_path=DB_PATH) -> list[dict[str, Any]]:
    """Return recent research sessions ordered by most recent activity."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT s.*, COUNT(r.id) AS run_count
            FROM sessions s
            LEFT JOIN runs r ON r.session_id = s.id
            GROUP BY s.id
            ORDER BY s.updated_at DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
    return [dict(row) for row in rows]


def create_run(
    session_id: str,
    user_query: str,
    budget_tier: str,
    budget_limit_tokens: int,
    run_id: str | None = None,
    db_path=DB_PATH,) -> dict[str, Any]:
    """Create a new agent execution run inside a session."""
    init_db(db_path)
    rid = run_id or _new_id()
    now = _utc_now_iso()
    cleaned_query = user_query.strip()

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (
                id, session_id, user_query, budget_tier, budget_limit_tokens,
                status, created_at
            )
            VALUES (?, ?, ?, ?, ?, 'running', ?)
            """,
            (rid, session_id, cleaned_query, budget_tier, int(budget_limit_tokens), now),
        )
        conn.execute(
            "UPDATE sessions SET updated_at = ?, budget_tier = ? WHERE id = ?",
            (now, budget_tier, session_id),
        )
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (rid,)).fetchone()
    return dict(row) if row else {"id": rid, "session_id": session_id}


def finalize_run(
    run_id: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    iterations_used: int,
    status: str = "completed",
    stop_reason: str | None = None,
    final_answer: str | None = None,
    db_path=DB_PATH,) -> None:
    """Persist final token counts, loop metrics, stop reason, and synthesis output for a run."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE runs
            SET prompt_tokens = ?,
                completion_tokens = ?,
                total_tokens = ?,
                iterations_used = ?,
                status = ?,
                stop_reason = ?,
                final_answer = ?,
                completed_at = ?
            WHERE id = ?
            """,
            (
                int(prompt_tokens),
                int(completion_tokens),
                int(total_tokens),
                int(iterations_used),
                status,
                stop_reason,
                final_answer,
                now,
                run_id,
            ),
        )
        row = conn.execute("SELECT session_id FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, row["session_id"]),
            )


def log_tool_trace(
    run_id: str,
    iteration_index: int,
    tool_name: str,
    tool_input: Any,
    tool_output: Any,
    tokens_at_step: int = 0,
    trace_id: str | None = None,
    db_path=DB_PATH,) -> str:
    """Record a single tool call input and output within an agent run."""
    tid = trace_id or _new_id()
    now = _utc_now_iso()
    input_json = (
        tool_input if isinstance(tool_input, str) else json.dumps(tool_input, default=str)
    )
    output_json = (
        tool_output if isinstance(tool_output, str) else json.dumps(tool_output, default=str)
    )

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO tool_traces (
                id, run_id, iteration_index, tool_name,
                tool_input_json, tool_output_json, tokens_at_step, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tid,
                run_id,
                int(iteration_index),
                tool_name,
                input_json,
                output_json,
                int(tokens_at_step),
                now,
            ),
        )
    return tid


def upsert_cached_papers(
    papers: list[dict[str, Any]],
    run_id: str | None = None,
    db_path=DB_PATH,) -> int:
    """Insert or refresh cached arXiv paper metadata records. Returns count processed."""
    if not papers:
        return 0

    now = _utc_now_iso()
    processed = 0

    with get_connection(db_path) as conn:
        for paper in papers:
            arxiv_id = str(paper.get("arxiv_id", "")).strip()
            title = str(paper.get("title", "")).strip()
            if not arxiv_id or not title:
                continue

            authors = paper.get("authors") or []
            categories = paper.get("categories") or []
            authors_json = (
                authors if isinstance(authors, str) else json.dumps(list(authors), default=str)
            )
            categories_json = (
                categories
                if isinstance(categories, str)
                else json.dumps(list(categories), default=str)
            )

            conn.execute(
                """
                INSERT INTO cached_papers (
                    arxiv_id, title, authors_json, published_date, categories_json,
                    abstract, abs_url, pdf_url, first_seen_run_id, last_seen_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(arxiv_id) DO UPDATE SET
                    title = excluded.title,
                    authors_json = excluded.authors_json,
                    published_date = COALESCE(excluded.published_date, cached_papers.published_date),
                    categories_json = excluded.categories_json,
                    abstract = excluded.abstract,
                    abs_url = COALESCE(excluded.abs_url, cached_papers.abs_url),
                    pdf_url = COALESCE(excluded.pdf_url, cached_papers.pdf_url),
                    last_seen_at = excluded.last_seen_at
                """,
                (
                    arxiv_id,
                    title,
                    authors_json,
                    paper.get("published_date"),
                    categories_json,
                    str(paper.get("abstract", "")).strip(),
                    paper.get("abs_url"),
                    paper.get("pdf_url"),
                    run_id,
                    now,
                ),
            )
            processed += 1

    return processed


def get_cached_papers(arxiv_ids: list[str], db_path=DB_PATH) -> list[dict[str, Any]]:
    """Fetch cached arXiv papers matching the given IDs."""
    cleaned_ids = [aid.strip() for aid in arxiv_ids if aid and aid.strip()]
    if not cleaned_ids:
        return []

    placeholders = ", ".join("?" for _ in cleaned_ids)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM cached_papers WHERE arxiv_id IN ({placeholders})",
            cleaned_ids,
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["authors"] = json.loads(item.pop("authors_json") or "[]")
        item["categories"] = json.loads(item.pop("categories_json") or "[]")
        results.append(item)
    return results


def get_session_runs(session_id: str, db_path=DB_PATH) -> list[dict[str, Any]]:
    """Return all runs for a session in chronological order, including parsed tool traces."""
    with get_connection(db_path) as conn:
        run_rows = conn.execute(
            """
            SELECT * FROM runs
            WHERE session_id = ?
            ORDER BY created_at ASC
            """,
            (session_id,),
        ).fetchall()

        runs: list[dict[str, Any]] = []
        for r_row in run_rows:
            run_dict = dict(r_row)
            trace_rows = conn.execute(
                """
                SELECT * FROM tool_traces
                WHERE run_id = ?
                ORDER BY iteration_index ASC, created_at ASC
                """,
                (run_dict["id"],),
            ).fetchall()

            traces: list[dict[str, Any]] = []
            for t_row in trace_rows:
                t_dict = dict(t_row)
                try:
                    t_dict["tool_input"] = json.loads(t_dict.pop("tool_input_json"))
                except (TypeError, json.JSONDecodeError):
                    t_dict["tool_input"] = t_dict.pop("tool_input_json")
                try:
                    t_dict["tool_output"] = json.loads(t_dict.pop("tool_output_json"))
                except (TypeError, json.JSONDecodeError):
                    t_dict["tool_output"] = t_dict.pop("tool_output_json")
                traces.append(t_dict)

            run_dict["tool_traces"] = traces
            runs.append(run_dict)

    return runs