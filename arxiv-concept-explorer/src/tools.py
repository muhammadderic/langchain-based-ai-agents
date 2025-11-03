"""Read-only arXiv search tool for iterative literature exploration."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import arxiv
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.budget import BudgetTracker, trim_text
from src.config import (
    ARXIV_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_ARXIV_MAX_RESULTS,
    MAX_ARXIV_MAX_RESULTS,
    MIN_ARXIV_MAX_RESULTS,
    get_tier_config,
)

SortOption = Literal["relevance", "submitted_date", "last_updated"]

_CATEGORY_PATTERN = re.compile(r"^[a-zA-Z\-]+(?:\.[a-zA-Z\-]+)?$")

# Shared polite client; no files or SQLite connections are touched in this module.
_ARXIV_CLIENT = arxiv.Client(
    page_size=MAX_ARXIV_MAX_RESULTS,
    delay_seconds=3.0,
    num_retries=2,
)


class SearchArxivInput(BaseModel):
    """Validated input schema for the single search_arxiv_papers tool."""

    query: str = Field(
        ...,
        description=(
            "Focused search keywords, method names, datasets, or baseline terms "
            "(e.g., 'dense passage retrieval colbert natural questions')."
        ),
    )
    category: str | None = Field(
        default=None,
        description=(
            "Optional arXiv category filter such as 'cs.CL', 'cs.LG', 'cs.AI', or 'stat.ML'."
        ),
    )
    sort_by: SortOption = Field(
        default="relevance",
        description="Sort ordering: 'relevance', 'submitted_date', or 'last_updated'.",
    )
    max_results: int = Field(
        default=DEFAULT_ARXIV_MAX_RESULTS,
        ge=MIN_ARXIV_MAX_RESULTS,
        le=MAX_ARXIV_MAX_RESULTS,
        description=(
            f"Number of papers to fetch ({MIN_ARXIV_MAX_RESULTS} to {MAX_ARXIV_MAX_RESULTS}). "
            "Use smaller values (3-5) on broad or exploratory passes."
        ),
    )


def _normalize_query(raw_query: str) -> str:
    """Normalize whitespace and strip noisy punctuation while keeping search terms intact."""
    cleaned = " ".join((raw_query or "").split())
    # Remove unbalanced/stray quotes or control characters that often return zero hits.
    cleaned = re.sub(r"[\x00-\x1f\"“”`]+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned[:240]


def _normalize_category(raw_category: str | None) -> str | None:
    """Validate and normalize an arXiv category code (e.g., 'cs.cl' -> 'cs.CL')."""
    if not raw_category:
        return None
    cleaned = raw_category.strip()
    if not cleaned or cleaned.lower() in {"all", "any", "none"}:
        return None
    if cleaned.lower().startswith("cat:"):
        cleaned = cleaned[4:].strip()
    if not _CATEGORY_PATTERN.match(cleaned):
        return None
    parts = cleaned.split(".", 1)
    if len(parts) == 2:
        return f"{parts[0].lower()}.{parts[1].upper()}"
    return parts[0].lower()


def _normalize_sort(sort_by: str | None) -> tuple[SortOption, arxiv.SortCriterion]:
    """Map user/LLM sort preference to an arxiv.SortCriterion."""
    normalized = (sort_by or "relevance").strip().lower()
    mapping: dict[str, tuple[SortOption, arxiv.SortCriterion]] = {
        "relevance": ("relevance", arxiv.SortCriterion.Relevance),
        "submitted_date": ("submitted_date", arxiv.SortCriterion.SubmittedDate),
        "last_updated": ("last_updated", arxiv.SortCriterion.LastUpdatedDate),
    }
    return mapping.get(normalized, ("relevance", arxiv.SortCriterion.Relevance))


def _clamp_max_results(max_results: int | None) -> int:
    """Enforce strict bounds on requested result count."""
    if max_results is None:
        return DEFAULT_ARXIV_MAX_RESULTS
    return max(MIN_ARXIV_MAX_RESULTS, min(MAX_ARXIV_MAX_RESULTS, int(max_results)))


def _build_arxiv_query(query: str, category: str | None) -> str:
    """Compose an arXiv API query string combining keywords and optional category."""
    if category and f"cat:{category}" not in query:
        # Wrap multi-word keyword phrases cleanly when combining with a category filter.
        term_expr = f"({query})" if " " in query and " AND " not in query and " OR " not in query else query
        return f"cat:{category} AND {term_expr}"
    return query


def _extract_arxiv_id(result: arxiv.Result) -> str:
    """Extract clean arXiv identifier (without version suffix when available)."""
    try:
        short_id = result.get_short_id()
        if short_id:
            return re.sub(r"v\d+$", "", short_id.strip())
    except Exception:
        pass
    entry_id = getattr(result, "entry_id", "") or ""
    tail = entry_id.rstrip("/").split("/")[-1]
    return re.sub(r"v\d+$", "", tail.strip())


def _format_paper(result: arxiv.Result, abstract_chars: int) -> dict[str, Any]:
    """Convert an arxiv.Result into a compact, budget-trimmed metadata record."""
    published_str = None
    published_dt = getattr(result, "published", None)
    if published_dt is not None:
        try:
            published_str = published_dt.date().isoformat()
        except Exception:
            published_str = str(published_dt)

    authors = [
        getattr(author, "name", str(author)).strip()
        for author in (getattr(result, "authors", None) or [])
        if getattr(author, "name", str(author)).strip()
    ][:8]

    categories = [str(cat).strip() for cat in (getattr(result, "categories", None) or []) if str(cat).strip()]
    raw_abstract = getattr(result, "summary", "") or ""

    return {
        "arxiv_id": _extract_arxiv_id(result),
        "title": " ".join((getattr(result, "title", "") or "").split()),
        "authors": authors,
        "published_date": published_str,
        "categories": categories,
        "abstract": trim_text(raw_abstract, abstract_chars),
        "abs_url": getattr(result, "entry_id", None),
        "pdf_url": getattr(result, "pdf_url", None),
    }


def execute_arxiv_search(
    query: str,
    category: str | None = None,
    sort_by: SortOption = "relevance",
    max_results: int = DEFAULT_ARXIV_MAX_RESULTS,
    budget_tracker: BudgetTracker | None = None,) -> dict[str, Any]:
    """Execute a read-only arXiv search and return structured, budget-aware results."""
    normalized_query = _normalize_query(query)
    normalized_category = _normalize_category(category)
    normalized_sort, sort_criterion = _normalize_sort(sort_by)
    bounded_max = _clamp_max_results(max_results)

    if not normalized_query and not normalized_category:
        return {
            "status": "invalid_input",
            "error": "Provide a non-empty search query or a valid arXiv category (e.g., 'cs.CL').",
            "query": normalized_query,
            "category": normalized_category,
            "sort_by": normalized_sort,
            "result_count": 0,
            "papers": [],
        }

    if not normalized_query and normalized_category:
        # Avoid overly broad category dumps; guide the caller toward keywords.
        return {
            "status": "query_too_broad",
            "error": (
                f"Category '{normalized_category}' alone is too broad. "
                "Include specific keywords for the method, dataset, or baseline."
            ),
            "query": "",
            "category": normalized_category,
            "sort_by": normalized_sort,
            "result_count": 0,
            "papers": [],
        }

    abstract_chars = (
        budget_tracker.effective_abstract_chars()
        if budget_tracker is not None
        else get_tier_config(None).max_abstract_chars
    )
    compiled_query = _build_arxiv_query(normalized_query, normalized_category)

    try:
        search = arxiv.Search(
            query=compiled_query,
            max_results=bounded_max,
            sort_by=sort_criterion,
        )
        papers: list[dict[str, Any]] = []
        for item in _ARXIV_CLIENT.results(search):
            papers.append(_format_paper(item, abstract_chars))
            if len(papers) >= bounded_max:
                break

        if not papers:
            return {
                "status": "no_results",
                "message": (
                    "No matching arXiv papers found. Try broader keywords, fewer constraints, "
                    "or removing/changing the category filter."
                ),
                "query": normalized_query,
                "compiled_query": compiled_query,
                "category": normalized_category,
                "sort_by": normalized_sort,
                "result_count": 0,
                "papers": [],
            }

        return {
            "status": "ok",
            "query": normalized_query,
            "compiled_query": compiled_query,
            "category": normalized_category,
            "sort_by": normalized_sort,
            "result_count": len(papers),
            "papers": papers,
        }

    except TimeoutError as exc:
        return {
            "status": "timeout",
            "error": f"arXiv request timed out after {ARXIV_REQUEST_TIMEOUT_SECONDS}s: {exc}",
            "query": normalized_query,
            "compiled_query": compiled_query,
            "category": normalized_category,
            "sort_by": normalized_sort,
            "result_count": 0,
            "papers": [],
        }
    except Exception as exc:
        err_text = str(exc)
        status = "rate_limited" if ("429" in err_text or "rate" in err_text.lower()) else "api_error"
        return {
            "status": status,
            "error": f"arXiv search failed ({status}): {err_text}",
            "query": normalized_query,
            "compiled_query": compiled_query,
            "category": normalized_category,
            "sort_by": normalized_sort,
            "result_count": 0,
            "papers": [],
        }


@tool("search_arxiv_papers", args_schema=SearchArxivInput)
def search_arxiv_papers(
    query: str,
    category: str | None = None,
    sort_by: SortOption = "relevance",
    max_results: int = DEFAULT_ARXIV_MAX_RESULTS,) -> str:
    """Search arXiv paper metadata (titles, authors, dates, categories, URLs, and abstracts).

    Read-only research tool. Use iterative queries with specific methods, datasets, or
    baseline names, and refine categories or keywords if results are noisy or empty.
    """
    payload = execute_arxiv_search(
        query=query,
        category=category,
        sort_by=sort_by,
        max_results=max_results,
        budget_tracker=None,
    )
    return json.dumps(payload, ensure_ascii=False)