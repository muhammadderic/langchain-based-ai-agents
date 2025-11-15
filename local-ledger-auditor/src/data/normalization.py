"""
Transaction normalization and validation for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- Map varied bank CSV/SQLite column names onto a canonical transaction schema.
- Normalize dates, descriptions, merchant names, amounts, currency, and
  transaction direction into consistent types/conventions.
- Flag (never silently drop) rows that fail validation.
- Produce human-readable import warnings summarizing what was done.

Input: an IngestionResult from data/ingestion.py (raw, unvalidated DataFrame).
Output: a NormalizationResult with the canonical DataFrame ready for Step 5
(DuckDB ledger registration). No AI/LLM involvement anywhere in this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.data.ingestion import IngestionResult

# --------------------------------------------------------------------------
# Canonical schema
# --------------------------------------------------------------------------

# Every normalized row has exactly these columns, in this order.
CANONICAL_COLUMNS: list[str] = [
    "date",             # pandas Timestamp (NaT if unparsable)
    "description",      # cleaned free-text description as it appeared
    "merchant",         # best-effort extracted merchant name
    "amount",           # signed float: negative = outflow, positive = inflow
    "currency",         # ISO-ish currency code string, "UNKNOWN" if absent
    "direction",         # "debit" or "credit", derived from amount sign
    "category",         # best-effort guess, "" if none available
    "is_valid",         # bool — True if the row passed validation
    "validation_issue", # "" if valid, else a short reason string
]

# Column-name aliases per canonical field. Matching is case-insensitive and
# ignores whitespace/underscores, so "Transaction Date" and "txn_date" both
# match "date".
_COLUMN_ALIASES: dict[str, list[str]] = {
    "date": ["date", "transactiondate", "txndate", "postingdate", "postdate",
             "tanggal", "tanggaltransaksi"],
    "description": ["description", "details", "memo", "narrative", "transactiondetails",
                     "keterangan"],
    "merchant": ["merchant", "payee", "merchantname", "counterparty"],
    "amount": ["amount", "transactionamount", "value"],
    "debit": ["debit", "debitamount", "withdrawal"],  # "debit" already matches Indonesian "Debit"
    "credit": ["credit", "creditamount", "deposit",
               "kredit"],
    "currency": ["currency", "currencycode", "ccy",
                 "matauang"],
    "direction": ["direction", "type", "transactiontype", "drcr"],
    "category": ["category", "categoryname", "classification",
                 "kategori"],
}


def _normalize_key(name: str) -> str:
    """Collapse a column name to lowercase alnum-only for alias matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _find_column(df: pd.DataFrame, field_name: str) -> str | None:
    """Return the first actual column name in df matching a field's aliases."""
    normalized_lookup = {_normalize_key(col): col for col in df.columns}
    for alias in _COLUMN_ALIASES[field_name]:
        if alias in normalized_lookup:
            return normalized_lookup[alias]
    return None


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------

@dataclass
class NormalizationResult:
    """Canonical, validated transaction data ready for the DuckDB ledger."""
    dataframe: pd.DataFrame      # always has exactly CANONICAL_COLUMNS
    total_rows: int
    valid_rows: int
    invalid_rows: int
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Field-level normalizers
# --------------------------------------------------------------------------

def _normalize_dates(raw: pd.Series) -> tuple[pd.Series, int]:
    """
    Parse dates from mixed formats (ISO, US, EU, etc.) using pandas' flexible
    inference. Returns (parsed_series, unparsable_count). Unparsable values
    become NaT and are flagged invalid downstream, never dropped here.
    """
    parsed = pd.to_datetime(raw, errors="coerce", format="mixed")
    unparsable = int(parsed.isna().sum() - raw.isna().sum())
    return parsed, max(unparsable, 0)


def _normalize_amount(df: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """
    Produce a single signed `amount` column (negative = outflow) from either:
    (a) one signed 'amount'-like column, or
    (b) separate debit/credit columns.
    """
    warnings: list[str] = []
    amount_col = _find_column(df, "amount")
    debit_col = _find_column(df, "debit")
    credit_col = _find_column(df, "credit")

    def to_numeric(series: pd.Series) -> pd.Series:
        # Strip common currency symbols/thousands separators before parsing,
        # e.g. "$1,234.56" or "(45.00)" (parentheses = negative, common in
        # bank exports).
        cleaned = (
            series.astype(str)
            .str.replace(r"[^\d.\-()]", "", regex=True)
        )
        is_paren_negative = cleaned.str.startswith("(") & cleaned.str.endswith(")")
        cleaned = cleaned.str.strip("()")
        numeric = pd.to_numeric(cleaned, errors="coerce")
        numeric = numeric.where(~is_paren_negative, -numeric)
        return numeric

    if amount_col is not None:
        amount = to_numeric(df[amount_col])
    elif debit_col is not None or credit_col is not None:
        debit = to_numeric(df[debit_col]) if debit_col is not None else 0.0
        credit = to_numeric(df[credit_col]) if credit_col is not None else 0.0
        debit = debit.fillna(0.0) if isinstance(debit, pd.Series) else 0.0
        credit = credit.fillna(0.0) if isinstance(credit, pd.Series) else 0.0
        # Debit = outflow (negative), credit = inflow (positive).
        amount = credit - debit
        warnings.append(
            "Merged separate debit/credit columns into a single signed 'amount' "
            "(debit = negative outflow, credit = positive inflow)."
        )
    else:
        raise ValueError(
            "Could not find an amount column, or debit/credit columns, in the source data."
        )

    return amount, warnings


def _normalize_direction(amount: pd.Series, df: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """
    Derive debit/credit direction from the signed amount (authoritative),
    cross-checking against any existing direction/type column and warning
    on conflicts rather than silently overriding the user's data.
    """
    warnings: list[str] = []
    derived = amount.apply(lambda v: "credit" if pd.notna(v) and v >= 0 else "debit")

    existing_col = _find_column(df, "direction")
    if existing_col is not None:
        existing = (
            df[existing_col]
            .astype(str)
            .str.lower()
            .str.strip()
            .replace({"dr": "debit", "cr": "credit", "withdrawal": "debit", "deposit": "credit"})
        )
        mismatches = int((existing.isin(["debit", "credit"]) & (existing != derived)).sum())
        if mismatches > 0:
            warnings.append(
                f"{mismatches} row(s) had a direction/type column that disagreed with the "
                "amount's sign; the amount sign was treated as authoritative."
            )

    return derived, warnings


def _normalize_currency(df: pd.DataFrame, row_count: int) -> tuple[pd.Series, list[str]]:
    """Normalize currency codes, defaulting to 'UNKNOWN' when absent."""
    warnings: list[str] = []
    currency_col = _find_column(df, "currency")
    if currency_col is None:
        warnings.append("No currency column found; assumed 'UNKNOWN' for all rows.")
        return pd.Series(["UNKNOWN"] * row_count), warnings

    currency = df[currency_col].astype(str).str.strip().str.upper()
    currency = currency.replace({"NAN": "UNKNOWN", "": "UNKNOWN"})
    return currency, warnings


def _extract_merchant(description: str) -> str:
    """
    Best-effort merchant extraction from a free-text description: strip
    common bank boilerplate (card suffixes, reference numbers) and trim to
    a short leading phrase. This is intentionally simple heuristics, not
    NLP — good enough for grouping in Step 6's duplicate-subscription checks.
    """
    if not description:
        return ""
    text = re.sub(r"\b(card|ref|auth|txn)[\s:#-]*\w+", "", description, flags=re.IGNORECASE)
    text = re.sub(r"\d{4,}", "", text)  # drop long reference numbers
    text = re.sub(r"\s{2,}", " ", text).strip(" -*#")
    return text[:60] if text else description[:60]


def _guess_category(description: str, existing: str) -> str:
    """
    Light heuristic category hint, used ONLY when no category was already
    provided. Transfers and refunds are flagged here because they affect
    how spending totals should be interpreted (Step 6/11 build on this);
    deeper duplicate/recurring detection stays out of scope for this step.
    """
    if existing:
        return existing
    lowered = description.lower()
    if any(word in lowered for word in ["transfer", "xfer", "ach transfer"]):
        return "Transfer"
    if any(word in lowered for word in ["refund", "reversal", "chargeback"]):
        return "Refund"
    return ""


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def normalize_transactions(ingestion_result: IngestionResult) -> NormalizationResult:
    """
    Convert a raw IngestionResult into the canonical transaction schema.

    Invalid rows (unparsable date or amount) are kept in the output with
    is_valid=False and a validation_issue message — never dropped here.
    """
    df = ingestion_result.dataframe.copy()
    warnings: list[str] = list(ingestion_result.warnings)  # carry Step 3 warnings forward
    row_count = len(df)

    # --- description (required for merchant/category heuristics) ---
    desc_col = _find_column(df, "description")
    if desc_col is not None:
        description = df[desc_col].astype(str).str.strip().fillna("")
    else:
        description = pd.Series([""] * row_count)
        warnings.append("No description column found; descriptions left blank.")

    # --- date ---
    date_col = _find_column(df, "date")
    if date_col is None:
        raise ValueError("Could not find a date column in the source data.")
    date, unparsable_dates = _normalize_dates(df[date_col])
    if unparsable_dates > 0:
        warnings.append(f"{unparsable_dates} row(s) had an unparsable date.")

    # --- amount (and merged debit/credit) ---
    amount, amount_warnings = _normalize_amount(df)
    warnings.extend(amount_warnings)
    unparsable_amounts = int(amount.isna().sum())
    if unparsable_amounts > 0:
        warnings.append(f"{unparsable_amounts} row(s) had a non-numeric amount.")

    # --- direction (derived from amount, cross-checked) ---
    direction, direction_warnings = _normalize_direction(amount, df)
    warnings.extend(direction_warnings)

    # --- currency ---
    currency, currency_warnings = _normalize_currency(df, row_count)
    warnings.extend(currency_warnings)

    # --- merchant ---
    merchant = description.apply(_extract_merchant)

    # --- category ---
    existing_category_col = _find_column(df, "category")
    existing_category = (
        df[existing_category_col].astype(str).str.strip().fillna("")
        if existing_category_col is not None
        else pd.Series([""] * row_count)
    )
    category = [
        _guess_category(d, c) for d, c in zip(description, existing_category)
    ]

    # --- assemble canonical frame ---
    normalized = pd.DataFrame({
        "date": date,
        "description": description,
        "merchant": merchant,
        "amount": amount,
        "currency": currency,
        "direction": direction,
        "category": category,
    })

    # --- validation: flag, never drop ---
    issues = pd.Series([""] * row_count, dtype="object")
    bad_date = normalized["date"].isna()
    bad_amount = normalized["amount"].isna()
    issues = issues.mask(bad_date & bad_amount, "unparsable date and amount")
    issues = issues.mask(bad_date & ~bad_amount, "unparsable date")
    issues = issues.mask(~bad_date & bad_amount, "unparsable amount")
    normalized["is_valid"] = issues == ""
    normalized["validation_issue"] = issues

    normalized = normalized[CANONICAL_COLUMNS]

    valid_rows = int(normalized["is_valid"].sum())
    invalid_rows = row_count - valid_rows
    if invalid_rows > 0:
        warnings.append(
            f"{invalid_rows} of {row_count} row(s) failed validation and are "
            "excluded from analysis but retained in the import report."
        )

    return NormalizationResult(
        dataframe=normalized,
        total_rows=row_count,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        warnings=warnings,
    )