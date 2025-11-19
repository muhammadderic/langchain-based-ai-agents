"""Safe logging helpers that redact API keys and sensitive local file paths."""

from __future__ import annotations

import logging
import re
from pathlib import Path

# Matches common Groq/Bearer/OpenAI-style tokens and explicit secret assignments.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgsk_[A-Za-z0-9_-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._-]{8,}"), r"\1 [REDACTED_TOKEN]"),
    (
        re.compile(
            r"(?i)\b(groq_api_key|api_key|secret_key|token|password)\b\s*[:=]\s*['\"]?([^\s,'\";]+)['\"]?"
        ),
        r"\1=[REDACTED]",
    ),
)

# Matches Windows drive paths (e.g. C:\Users\...) and POSIX home/user paths (/Users/..., /home/...).
_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z]:\\(?:[^\\\s\"']+\\)*[^\\\s\"']+"), _REDACTED_WIN := "[REDACTED_PATH]"),
    (re.compile(r"/(?:Users|home|var|tmp|etc|opt)/[^\s\"']+"), "[REDACTED_PATH]"),
)


def sanitize_text(text: str, extra_sensitive: list[str] | None = None) -> str:
    """Redact API keys, sensitive values, and local filesystem paths from a string."""
    if not text:
        return text

    sanitized = text

    # Redact any explicitly registered runtime secrets or exact local paths first.
    if extra_sensitive:
        for secret in sorted((s for s in extra_sensitive if s), key=len, reverse=True):
            sanitized = sanitized.replace(secret, "[REDACTED]")

    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)

    for pattern, replacement in _PATH_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)

    return sanitized


class RedactingFormatter(logging.Formatter):
    """Formatter that sanitizes both the log message and formatted exception output."""

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        extra_sensitive: list[str] | None = None,) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._extra_sensitive = extra_sensitive or []

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return sanitize_text(rendered, extra_sensitive=self._extra_sensitive)


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs sensitive strings in place on LogRecords."""

    def __init__(self, extra_sensitive: list[str] | None = None) -> None:
        super().__init__()
        self._extra_sensitive = extra_sensitive or []

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = sanitize_text(record.msg, extra_sensitive=self._extra_sensitive)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: sanitize_text(v, extra_sensitive=self._extra_sensitive) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    sanitize_text(arg, extra_sensitive=self._extra_sensitive) if isinstance(arg, str) else arg
                    for arg in record.args
                )
        return True


def get_logger(
    name: str,
    level: str = "INFO",
    sensitive_values: list[str] | None = None,) -> logging.Logger:
    """Return a configured logger with secret and local-path redaction enabled."""
    logger = logging.getLogger(name)
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(resolved_level)
    logger.propagate = False

    extra_sensitive: list[str] = list(sensitive_values or [])
    try:
        home_dir = str(Path.home())
        if home_dir:
            extra_sensitive.append(home_dir)
    except OSError:
        pass

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(resolved_level)
        formatter = RedactingFormatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
            extra_sensitive=extra_sensitive,
        )
        handler.setFormatter(formatter)
        handler.addFilter(RedactingFilter(extra_sensitive=extra_sensitive))
        logger.addHandler(handler)

    return logger