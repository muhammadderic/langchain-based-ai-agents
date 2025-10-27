"""Run lifecycle persistence: create, finalize, and fetch runs with nested traces."""

from __future__ import annotations

import json
from typing import Any

from src.config import DB_PATH
from src.db.connection import _new_id, _utc_now_iso, get_connection, init_db


def create_run(
    session_id: str,
    user_query: str,
    budget_tier: str,
    budget_limit_tokens: int,
    run_id: str | None = None,
    db_path=DB_PATH,
) -> dict[str, Any]:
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
    db_path=DB_PATH,
) -> None:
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