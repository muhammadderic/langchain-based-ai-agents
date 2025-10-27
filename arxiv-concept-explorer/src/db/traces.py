"""Tool call trace persistence for agent runs."""

from __future__ import annotations

import json
from typing import Any

from src.config import DB_PATH
from src.db.connection import _new_id, _utc_now_iso, get_connection


def log_tool_trace(
    run_id: str,
    iteration_index: int,
    tool_name: str,
    tool_input: Any,
    tool_output: Any,
    tokens_at_step: int = 0,
    trace_id: str | None = None,
    db_path=DB_PATH,
) -> str:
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