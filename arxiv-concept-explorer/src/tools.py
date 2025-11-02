"""Read-only arXiv search tool for the research agent.

Architectural rules enforced here:
- STRICTLY read-only: no file writes, no sqlite3 access, no Streamlit imports.
- Budget-aware payload formatting: abstracts are trimmed via
  ``src.budget.trimming.trim_abstract`` against the active ``BudgetTracker``.
- All external failures (timeouts, rate limits, empty results, bad args) are
  converted into recoverable plain-text messages so the agent loop can continue.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Optional

import arxiv
from langchain_core.tools import tool

from src import config
from src.budget import BudgetTracker, trim_abstract

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Active tracker context (set per-run by src/agent.py; lazy fallback otherwise)
# ---------------------------------------------------------------------------
_ACTIVE_TRACKER: Optional[BudgetTracker] = None

# Accepted sort options -> arxiv.SortCriterion
_SORT_MAP: dict[str, arxiv.SortCriterion] = {
    "relevance": arxiv.SortCriterion.Relevance,
    "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
    "submittedDate": arxiv.SortCriterion.SubmittedDate,
}

# Reject absurdly short/empty category tokens and cap category list length.
_MAX_CATEGORIES = 5
_MIN_QUERY_LEN = 2
_MAX_QUERY_LEN = 256


def set_active_tracker(tracker: Optional[BudgetTracker]) -> None:
    """Bind the per-run BudgetTracker used to trim tool payloads.

    Called by the agent orchestrator (Step 7) at the start of each run.
    Passing ``None`` clears the binding (useful between runs / in tests).
    """
    global _ACTIVE_TRACKER
    _ACTIVE_TRACKER = tracker


def _get_tracker() -> BudgetTracker:
    """Return the active tracker, or a safe default one for standalone use."""
    if _ACTIVE_TRACKER is not None:
        return _ACTIVE_TRACKER
    # Fallback: default 10K tier so the tool works in isolation (tests, REPL).
    return BudgetTracker(tier="10K")


# ---------------------------------------------------------------------------
# Argument sanitization (pure helpers, no network calls)
# ---------------------------------------------------------------------------
def _sanitize_query(query: Any) -> str:
    """Normalize a raw query string; return '' if it is unusable."""
    if query is None:
        return ""
    text = " ".join(str(query).split())  # collapse whitespace/newlines
    if len(text) < _MIN_QUERY_LEN:
        return ""
    return text[:_MAX_QUERY_LEN]


def _sanitize_categories(categories: Any) -> list[str]:
    """Normalize arXiv category filters (e.g. 'cs.CL', 'cs.LG').

    Accepts a list/tuple of strings or a single comma-separated string.
    Drops empty entries and caps the count.
    """
    if not categories:
        return []
    if isinstance(categories, str):
        raw = categories.split(",")
    elif isinstance(categories, (list, tuple, set)):
        raw = list(categories)
    else:
        return []

    cleaned: list[str] = []
    for item in raw:
        token = str(item).strip()
        # arXiv categories look like 'cs.CL' or 'stat.ML' (word.word, no spaces).
        if token and " " not in token and len(token) <= 32:
            cleaned.append(token)
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique = [c for c in cleaned if not (c in seen or seen.add(c))]
    return unique[:_MAX_CATEGORIES]


def _sanitize_max_results(max_results: Any) -> int:
    """Coerce and bound max_results to the configured [MIN, MAX] range."""
    try:
        n = int(max_results)
    except (TypeError, ValueError):
        n = config.DEFAULT_ARXIV_MAX_RESULTS
    return max(config.MIN_ARXIV_MAX_RESULTS, min(n, config.MAX_ARXIV_MAX_RESULTS))


def _sanitize_sort_by(sort_by: Any) -> str:
    """Whitelist the sort option; fall back to 'relevance'."""
    key = str(sort_by or "relevance").strip()
    return key if key in _SORT_MAP else "relevance"


# ---------------------------------------------------------------------------
# Payload formatting
# ---------------------------------------------------------------------------
def _short_authors(authors: list[Any], limit: int = 4) -> str:
    """Render author names, truncating long lists to keep payload small."""
    names = [getattr(a, "name", str(a)) for a in authors]
    if not names:
        return "Unknown authors"
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f", et al. (+{len(names) - limit} more)"


def _format_paper(index: int, result: arxiv.Result, tracker: BudgetTracker) -> str:
    """Format a single arXiv result into a compact, citable text block."""
    arxiv_id = result.get_short_id()
    title = " ".join((result.title or "Untitled").split())
    authors = _short_authors(list(result.authors or []))
    published = result.published.strftime("%Y-%m-%d") if result.published else "unknown date"
    categories = ", ".join(result.categories or []) or "uncategorized"
    abstract = trim_abstract(result.summary or "", tracker)
    url = result.entry_id or f"https://arxiv.org/abs/{arxiv_id}"

    return (
        f"[{index}] {title}\n"
        f"    arXiv ID: {arxiv_id}\n"
        f"    Authors: {authors}\n"
        f"    Published: {published}\n"
        f"    Categories: {categories}\n"
        f"    URL: {url}\n"
        f"    Abstract: {abstract}"
    )


# ---------------------------------------------------------------------------
# The single @tool
# ---------------------------------------------------------------------------
@tool
def search_arxiv_papers(
    query: str,
    categories: Optional[list[str]] = None,
    sort_by: Literal["relevance", "lastUpdatedDate", "submittedDate"] = "relevance",
    max_results: int = config.DEFAULT_ARXIV_MAX_RESULTS,
) -> str:
    """Search arXiv for papers matching a keyword query.

    Use this tool to find papers on a research topic, methodology, dataset, or
    baseline comparison. Returns structured metadata (arXiv ID, title, authors,
    published date, categories, URL, and a trimmed abstract) for each match.

    Args:
        query: Keyword search string, e.g. "retrieval augmented generation".
            Do NOT pass a full natural-language question; use concise keywords.
        categories: Optional arXiv category filters such as ["cs.CL", "cs.LG"].
            Narrow noisy queries with these.
        sort_by: One of "relevance", "lastUpdatedDate", or "submittedDate".
        max_results: Number of results to return (1 to the configured cap).

    Returns:
        A plain-text list of formatted paper records, or a status message
        explaining why no results were returned (empty query, no matches,
        rate limit, timeout). Never raises for external API failures.
    """
    # 1) Sanitize / validate BEFORE any network call.
    clean_query = _sanitize_query(query)
    if not clean_query:
        return (
            "ERROR: search_arxiv_papers received an empty or too-short query. "
            "Provide at least 2 characters of descriptive keywords."
        )

    clean_categories = _sanitize_categories(categories)
    clean_sort = _sanitize_sort_by(sort_by)
    clean_max = _sanitize_max_results(max_results)
    tracker = _get_tracker()

    # 2) Build the arXiv search. Full query string for category filtering.
    full_query = clean_query
    if clean_categories:
        cat_clause = " OR ".join(f"cat:{c}" for c in clean_categories)
        full_query = f"({clean_query}) AND ({cat_clause})"

    try:
        client = arxiv.Client(
            page_size=clean_max,
            delay_seconds=3.0,
            num_retries=2,
            timeout=config.ARXIV_REQUEST_TIMEOUT_SECONDS,
        )
        search = arxiv.Search(
            query=full_query,
            max_results=clean_max,
            sort_by=_SORT_MAP[clean_sort],
        )
        results = list(client.results(search))
    except arxiv.ArxivError as exc:
        logger.warning("arXiv API error for query=%r: %s", clean_query, exc)
        return (
            f"arXiv API error while searching for '{clean_query}': {exc}. "
            "The service may be rate-limiting; retry with a simpler query."
        )
    except TimeoutError:
        logger.warning("arXiv request timed out for query=%r", clean_query)
        return (
            f"arXiv request timed out for query '{clean_query}'. "
            "Try again or narrow the keywords."
        )
    except Exception as exc:  # noqa: BLE001 - tool boundary must never raise
        logger.exception("Unexpected arXiv search failure for query=%r", clean_query)
        return f"arXiv search failed unexpectedly: {exc}"

    # 3) Handle empty result sets gracefully with a reformulation hint.
    if not results:
        cat_hint = f" in categories {clean_categories}" if clean_categories else ""
        return (
            f"No papers found for query '{clean_query}'{cat_hint}. "
            "The query may be too narrow or too specific. Consider broadening "
            "the keywords, removing category filters, or trying related terms."
        )

    # 4) Format results with budget-aware abstract trimming.
    blocks = [_format_paper(i + 1, r, tracker) for i, r in enumerate(results)]
    header = (
        f"arXiv search results for '{clean_query}'"
        + (f" [categories: {', '.join(clean_categories)}]" if clean_categories else "")
        + f" (showing {len(results)} of max {clean_max}, sorted by {clean_sort}):"
    )
    return header + "\n\n" + "\n\n".join(blocks)