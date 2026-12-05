"""Monthly Buffer API quota tracking in state/quota.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_QUOTA_PATH = Path("state/quota.json")
MAX_MONTHLY_REQUESTS = 2500


class QuotaExceededError(RuntimeError):
    """Raised when the monthly Buffer API request limit is reached."""


def current_month_key(now: datetime | None = None) -> str:
    """Return the current UTC year-month key as YYYY-MM."""
    dt = now or datetime.now(timezone.utc)
    return dt.strftime("%Y-%m")


def load_quota(
    path: str | Path = DEFAULT_QUOTA_PATH,
    month: str | None = None,
) -> dict[str, Any]:
    """Load quota state, resetting automatically when a new month starts."""
    quota_path = Path(path)
    target_month = month or current_month_key()

    if quota_path.exists():
        try:
            data = json.loads(quota_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("month") == target_month:
                return {
                    "month": target_month,
                    "requests_used": int(data.get("requests_used", 0)),
                    "limit": int(data.get("limit", MAX_MONTHLY_REQUESTS)),
                }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    return {
        "month": target_month,
        "requests_used": 0,
        "limit": MAX_MONTHLY_REQUESTS,
    }


def save_quota(data: dict[str, Any], path: str | Path = DEFAULT_QUOTA_PATH) -> None:
    """Persist quota state to disk."""
    quota_path = Path(path)
    quota_path.parent.mkdir(parents=True, exist_ok=True)
    quota_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def can_make_request(
    cost: int = 1,
    path: str | Path = DEFAULT_QUOTA_PATH,
    month: str | None = None,
) -> bool:
    """Return True if making `cost` API requests stays within the monthly cap."""
    data = load_quota(path=path, month=month)
    return (data["requests_used"] + cost) <= data["limit"]


def require_quota(
    cost: int = 1,
    path: str | Path = DEFAULT_QUOTA_PATH,
    month: str | None = None,
) -> None:
    """Raise QuotaExceededError if the monthly Buffer API limit would be exceeded."""
    data = load_quota(path=path, month=month)
    if (data["requests_used"] + cost) > data["limit"]:
        raise QuotaExceededError(
            f"Buffer API monthly quota reached ({data['requests_used']}/{data['limit']} "
            f"for {data['month']})."
        )


def record_request(
    cost: int = 1,
    path: str | Path = DEFAULT_QUOTA_PATH,
    month: str | None = None,
) -> dict[str, Any]:
    """Increment and persist the monthly Buffer API request counter."""
    data = load_quota(path=path, month=month)
    data["requests_used"] += cost
    save_quota(data, path=path)
    return data


def remaining_quota(
    path: str | Path = DEFAULT_QUOTA_PATH,
    month: str | None = None,
) -> int:
    """Return remaining Buffer API requests for the current month."""
    data = load_quota(path=path, month=month)
    return max(0, data["limit"] - data["requests_used"])
