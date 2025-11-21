"""Canonical schema normalization and validation for raw transaction DataFrames."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

CANONICAL_COLUMNS: tuple[str, ...] = (
    "txn_date",
    "merchant",
    "description",
    "amount",
    "currency",
    "direction",
    "category",
    "is_transfer",
    "is_refund",
    "is_duplicate_candidate",
)

REQUIRED_CANONICAL_FIELDS: tuple[str, ...] = ("txn_date", "merchant", "amount")
OPTIONAL_CANONICAL_FIELDS: tuple[str, ...] = ("currency", "direction", "category")

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "txn_date": (
        "txn_date",
        "transaction_date",
        "posting_date",
        "post_date",
        "date",
        "trans_date",
        "value_date",
        "booking_date",
    ),
    "merchant": (
        "merchant",
        "merchant_name",
        "payee",
        "counterparty",
        "vendor",
        "name",
    ),
    "description": (
        "description",
        "desc",
        "memo",
        "narrative",
        "details",
        "transaction_description",
        "particulars",
        "remarks",
    ),
    "amount": (
        "amount",
        "transaction_amount",
        "amt",
        "value",
        "debit_amount",
        "credit_amount",
        "sum",
    ),
    "currency": (
        "currency",
        "curr",
        "ccy",
        "iso_currency",
    ),
    "direction": (
        "direction",
        "type",
        "transaction_type",
        "txn_type",
        "dr_cr",
        "debit_credit",
        "flow",
    ),
    "category": (
        "category",
        "cat",
        "spending_category",
        "group",
        "tag",
        "label",
    ),
}

_TRANSFER_KEYWORDS_RE = re.compile(
    r"\b(transfer|xfer|trf|zelle|venmo|ach\s+transfer|internal\s+transfer|payment\s+to\s+card|card\s+payment|autopay)\b",
    re.IGNORECASE,
)
_REFUND_KEYWORDS_RE = re.compile(
    r"\b(refund|rebate|cashback|cash\s*back|reversal|chargeback)\b",
    re.IGNORECASE,
)
_CREDIT_WORDS = {"credit", "cr", "inflow", "deposit", "refund", "income", "positive"}
_DEBIT_WORDS = {"debit", "dr", "outflow", "withdrawal", "expense", "payment", "purchase", "negative"}


class NormalizationError(Exception):
    """Raised when a dataset cannot be normalized safely due to missing or ambiguous schema."""


@dataclass(frozen=True)
class ColumnMappingRequirement:
    """Describes missing required fields and candidate source columns for user mapping."""

    missing_fields: list[str]
    detected_mapping: dict[str, str | None]
    available_columns: list[str]


class ColumnMappingRequiredError(NormalizationError):
    """Raised when required canonical fields cannot be confidently auto-mapped."""

    def __init__(self, message: str, requirement: ColumnMappingRequirement) -> None:
        super().__init__(message)
        self.requirement = requirement


@dataclass(frozen=True)
class NormalizationResult:
    """Normalized transaction DataFrame along with validation counts and import warnings."""

    dataframe: pd.DataFrame
    column_mapping: dict[str, str | None]
    input_row_count: int
    normalized_row_count: int
    rejected_row_count: int
    warnings: list[str] = field(default_factory=list)
    rejection_reasons: dict[str, int] = field(default_factory=dict)


def _normalize_col_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Infer a best-effort mapping from canonical field names to raw DataFrame column names."""
    normalized_to_raw: dict[str, str] = {}
    for col in columns:
        key = _normalize_col_key(str(col))
        if key and key not in normalized_to_raw:
            normalized_to_raw[key] = str(col)

    mapping: dict[str, str | None] = {}
    for canonical_field in (*REQUIRED_CANONICAL_FIELDS, *OPTIONAL_CANONICAL_FIELDS):
        matched: str | None = None
        for alias in _FIELD_ALIASES[canonical_field]:
            alias_key = _normalize_col_key(alias)
            if alias_key in normalized_to_raw:
                matched = normalized_to_raw[alias_key]
                break
        if matched is None:
            # Substring fallback for slightly decorated bank headers (e.g., "Posting Date (UTC)").
            for raw_key, raw_col in normalized_to_raw.items():
                if any(raw_key.startswith(a) or f"_{a}" in raw_key for a in _FIELD_ALIASES[canonical_field]):
                    matched = raw_col
                    break
        mapping[canonical_field] = matched

    # If description is present but merchant is missing, allow description to serve as merchant source.
    if mapping.get("merchant") is None and mapping.get("description") is not None:
        mapping["merchant"] = mapping["description"]

    return mapping


def _parse_amount(raw_val: Any) -> float | None:
    """Parse currency-formatted or signed numeric strings into a finite float."""
    if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)):
        return None
    text = str(raw_val).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "na", "-"}:
        return None

    negative = False
    # Accounting parentheses denote negative values, e.g. "(45.20)" or "($45.20)".
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    # Strip currency symbols/codes and whitespace while preserving sign and decimal separators.
    cleaned = re.sub(r"[^\d.,+-]", "", text)
    if not cleaned or cleaned in {"+", "-", ".", ","}:
        return None

    if cleaned.startswith("-"):
        negative = True
        cleaned = cleaned[1:]
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:]

    # Handle comma vs dot decimal/thousands formats carefully.
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            # European format: 1.234,56 -> 1234.56
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            # US/ISO format: 1,234.56 -> 1234.56
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned and "." not in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) in {1, 2}:
            cleaned = f"{parts[0]}.{parts[1]}"
        else:
            cleaned = cleaned.replace(",", "")

    try:
        value = float(cleaned)
    except ValueError:
        return None

    if not pd.notna(value) or abs(value) == float("inf"):
        return None

    return -abs(value) if negative else value


def _parse_date_iso(raw_val: Any) -> str | None:
    """Parse a date value into ISO-8601 'YYYY-MM-DD' or return None if unparseable."""
    if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)):
        return None
    text = str(raw_val).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "na"}:
        return None

    # Pure digits (e.g. 20261115) can be ambiguous; require standard separators unless 8-digit YYYYMMDD.
    if re.fullmatch(r"\d{8}", text):
        dt = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
    else:
        dt = pd.to_datetime(text, errors="coerce")

    if pd.isna(dt):
        return None

    return dt.strftime("%Y-%m-%d")


def _infer_direction(amount: float, raw_direction: str | None, text_blob: str) -> str:
    """Normalize transaction direction to 'debit', 'credit', or 'unknown'."""
    if raw_direction:
        norm_dir = raw_direction.strip().lower()
        if norm_dir in _CREDIT_WORDS:
            return "credit"
        if norm_dir in _DEBIT_WORDS:
            return "debit"

    if amount < 0:
        return "debit"
    if amount > 0:
        if _REFUND_KEYWORDS_RE.search(text_blob):
            return "credit"
        return "credit"
    return "unknown"


def normalize_transactions(
    raw_df: pd.DataFrame,
    *,
    explicit_mapping: dict[str, str | None] | None = None,
    default_currency: str = "USD",) -> NormalizationResult:
    """Normalize a raw ingested DataFrame into the canonical transaction schema."""
    if raw_df is None or raw_df.empty:
        raise NormalizationError("Cannot normalize an empty transaction dataset.")

    available_cols = [str(c) for c in raw_df.columns]
    mapping = suggest_column_mapping(available_cols)

    if explicit_mapping:
        for field_name, source_col in explicit_mapping.items():
            if field_name in mapping:
                if source_col and source_col not in available_cols:
                    raise NormalizationError(
                        f"Mapped column '{source_col}' for '{field_name}' does not exist in dataset."
                    )
                mapping[field_name] = source_col or None

    missing_required = [f for f in REQUIRED_CANONICAL_FIELDS if not mapping.get(f)]
    if missing_required:
        raise ColumnMappingRequiredError(
            f"Missing required column mapping for: {', '.join(missing_required)}. "
            "Please select matching columns from your dataset.",
            ColumnMappingRequirement(
                missing_fields=missing_required,
                detected_mapping=mapping,
                available_columns=available_cols,
            ),
        )

    warnings: list[str] = []
    rejection_reasons: dict[str, int] = {}

    def _bump_rejection(reason: str) -> None:
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    date_col = mapping["txn_date"]
    merchant_col = mapping["merchant"]
    desc_col = mapping.get("description")
    amount_col = mapping["amount"]
    currency_col = mapping.get("currency")
    direction_col = mapping.get("direction")
    category_col = mapping.get("category")

    records: list[dict[str, Any]] = []
    currencies_seen: set[str] = set()
    missing_category_count = 0

    for _, row in raw_df.iterrows():
        iso_date = _parse_date_iso(row.get(date_col)) if date_col else None
        if not iso_date:
            _bump_rejection("invalid_or_missing_date")
            continue

        parsed_amount = _parse_amount(row.get(amount_col)) if amount_col else None
        if parsed_amount is None:
            _bump_rejection("invalid_or_missing_amount")
            continue

        raw_merchant = str(row.get(merchant_col) or "").strip() if merchant_col else ""
        raw_desc = str(row.get(desc_col) or "").strip() if desc_col else ""
        merchant_clean = re.sub(r"\s+", " ", raw_merchant)
        desc_clean = re.sub(r"\s+", " ", raw_desc if raw_desc else merchant_clean)

        if not merchant_clean and desc_clean:
            merchant_clean = desc_clean
        if not merchant_clean:
            _bump_rejection("missing_merchant_and_description")
            continue

        if currency_col:
            raw_curr = str(row.get(currency_col) or "").strip().upper()
            currency_clean = raw_curr if raw_curr else default_currency
        else:
            currency_clean = default_currency
        currencies_seen.add(currency_clean)

        raw_dir = str(row.get(direction_col) or "").strip() if direction_col else None
        combined_text = f"{merchant_clean} {desc_clean}".strip()
        direction_clean = _infer_direction(parsed_amount, raw_dir, combined_text)

        # Normalize signed amount consistently if explicit direction contradicts sign.
        signed_amount = parsed_amount
        if direction_clean == "debit" and signed_amount > 0:
            signed_amount = -signed_amount
        elif direction_clean == "credit" and signed_amount < 0:
            signed_amount = abs(signed_amount)

        if category_col:
            raw_cat = str(row.get(category_col) or "").strip()
            category_clean = re.sub(r"\s+", " ", raw_cat) if raw_cat else "Uncategorized"
        else:
            category_clean = "Uncategorized"

        if category_clean == "Uncategorized":
            missing_category_count += 1

        is_transfer = bool(_TRANSFER_KEYWORDS_RE.search(combined_text))
        is_refund = bool(_REFUND_KEYWORDS_RE.search(combined_text))

        records.append(
            {
                "txn_date": iso_date,
                "merchant": merchant_clean,
                "description": desc_clean,
                "amount": round(signed_amount, 2),
                "currency": currency_clean,
                "direction": direction_clean,
                "category": category_clean,
                "is_transfer": is_transfer,
                "is_refund": is_refund,
                "is_duplicate_candidate": False,
            }
        )

    rejected_count = sum(rejection_reasons.values())
    if not records:
        raise NormalizationError(
            "No valid transactions remained after validating dates, amounts, and merchant/description fields."
        )

    norm_df = pd.DataFrame(records, columns=list(CANONICAL_COLUMNS))

    # Flag exact/near-duplicate rows (same date, normalized merchant, amount, and description)
    # without silently deleting them, so the user and agent can audit candidates.
    dup_subset = ["txn_date", "merchant", "amount", "description"]
    dup_mask = norm_df.duplicated(subset=dup_subset, keep="first")
    if dup_mask.any():
        norm_df.loc[dup_mask, "is_duplicate_candidate"] = True
        warnings.append(
            f"Flagged {int(dup_mask.sum())} exact-match duplicate candidate row(s) for review; "
            "rows were kept in the ledger."
        )

    if len(currencies_seen) > 1:
        warnings.append(
            f"Multiple currencies detected ({', '.join(sorted(currencies_seen))}); "
            "amounts are not FX-converted and should be queried by currency."
        )

    if not currency_col:
        warnings.append(
            f"No currency column found; defaulted currency to '{default_currency}'."
        )

    if missing_category_count > 0:
        warnings.append(
            f"{missing_category_count} row(s) had missing or unmapped category and were labeled 'Uncategorized'."
        )

    transfer_count = int(norm_df["is_transfer"].sum())
    if transfer_count > 0:
        warnings.append(
            f"Flagged {transfer_count} likely transfer/payment row(s) (is_transfer=True) for careful spending analysis."
        )

    refund_count = int(norm_df["is_refund"].sum())
    if refund_count > 0:
        warnings.append(
            f"Flagged {refund_count} likely refund/rebate/reversal row(s) (is_refund=True)."
        )

    if rejected_count > 0:
        reason_summary = ", ".join(f"{k}: {v}" for k, v in sorted(rejection_reasons.items()))
        warnings.append(
            f"Rejected {rejected_count} invalid row(s) ({reason_summary})."
        )

    return NormalizationResult(
        dataframe=norm_df,
        column_mapping=mapping,
        input_row_count=len(raw_df),
        normalized_row_count=len(norm_df),
        rejected_row_count=rejected_count,
        warnings=warnings,
        rejection_reasons=rejection_reasons,
    )