"""Cached arXiv paper metadata persistence."""

from __future__ import annotations

import json
from typing import Any

from src.config import DB_PATH
from src.db.connection import _utc_now_iso, get_connection


def upsert_cached_papers(
    papers: list[dict[str, Any]],
    run_id: str | None = None,
    db_path=DB_PATH,
) -> int:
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