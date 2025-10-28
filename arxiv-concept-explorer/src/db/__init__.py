"""SQLite persistence package.

Re-exports the public persistence API so existing call sites can continue to use
`from src.db import create_session, create_run, ...` without change.
"""

from src.db.connection import get_connection, init_db
from src.db.papers import get_cached_papers, upsert_cached_papers
from src.db.runs import create_run, finalize_run, get_session_runs
from src.db.sessions import create_session, list_sessions, touch_session
from src.db.traces import log_tool_trace

__all__ = [
    "get_connection",
    "init_db",
    "create_session",
    "touch_session",
    "list_sessions",
    "create_run",
    "finalize_run",
    "get_session_runs",
    "log_tool_trace",
    "upsert_cached_papers",
    "get_cached_papers",
]