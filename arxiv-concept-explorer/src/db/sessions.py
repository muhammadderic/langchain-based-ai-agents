"""Session-level persistence: create, touch, and list research sessions."""

from __future__ import annotations

from typing import Any

from src.config import DB_PATH, DEFAULT_BUDGET_TIER
from src.db.connection import _new_id, _utc_now_iso, get_connection, init_db


def create_session(
    title: str | None = None,
    budget_tier: str = DEFAULT_BUDGET_TIER,
    session_id: str | None = None,
    db_path=DB_PATH,
) -> dict[str, Any]:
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
    db_path=DB_PATH,
) -> None:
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