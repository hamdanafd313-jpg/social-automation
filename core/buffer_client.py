"""Buffer Free API client with quota and queue-size enforcement."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from core.quota import DEFAULT_QUOTA_PATH, record_request, require_quota

load_dotenv()

logger = logging.getLogger(__name__)

BUFFER_API_BASE = "https://api.bufferapp.com/1"
MAX_QUEUE_SIZE = 10


class BufferClient:
    """Client for Buffer's Free API respecting monthly and queue limits."""

    def __init__(
        self,
        token: str | None = None,
        quota_path: str | Path = DEFAULT_QUOTA_PATH,
        max_queue_size: int = MAX_QUEUE_SIZE,
        max_retries: int = 3,
        backoff_base: float = 2.0,
    ) -> None:
        self.token = token or os.getenv("BUFFER_TOKEN", "")
        if not self.token:
            raise ValueError("BUFFER_TOKEN is required.")
        self.quota_path = Path(quota_path)
        self.max_queue_size = max_queue_size
        self.max_retries = max_retries
        self.backoff_base = backoff_base

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{BUFFER_API_BASE}{endpoint}"
        query = dict(params or {})
        query["access_token"] = self.token

        for attempt in range(self.max_retries):
            require_quota(cost=1, path=self.quota_path)
            resp = requests.request(method, url, params=query, data=data, timeout=30)
            record_request(cost=1, path=self.quota_path)

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                wait_s = self.backoff_base ** attempt
                logger.warning("Buffer API %s returned %s; retrying in %.1fs", endpoint, resp.status_code, wait_s)
                time.sleep(wait_s)
                continue

            resp.raise_for_status()
            return resp.json()

        raise RuntimeError(f"Buffer API request failed after {self.max_retries} attempts: {endpoint}")

    def list_channels(self) -> list[dict[str, Any]]:
        """List connected Buffer profiles/channels."""
        result = self._request("GET", "/profiles.json")
        return result if isinstance(result, list) else []

    def count_queued_posts(self, profile_id: str) -> int:
        """Return the number of pending/queued posts for a Buffer profile."""
        data = self._request("GET", f"/profiles/{profile_id}/updates/pending.json")
        if isinstance(data, dict):
            if "total" in data:
                return int(data["total"])
            updates = data.get("updates", [])
            return len(updates) if isinstance(updates, list) else 0
        return 0

    def publish_video(
        self,
        profile_id: str,
        video_url: str,
        caption: str,
        title: str = "",
        now: bool = False,
    ) -> dict[str, Any]:
        """Queue or publish a video to a Buffer profile, skipping if queue is full."""
        queued = self.count_queued_posts(profile_id)
        if queued >= self.max_queue_size:
            logger.warning(
                "Skipping Buffer post for profile %s: queue full (%d/%d).",
                profile_id,
                queued,
                self.max_queue_size,
            )
            return {
                "skipped": True,
                "reason": "queue_full",
                "queued": queued,
                "max_queue_size": self.max_queue_size,
            }

        payload: dict[str, Any] = {
            "profile_ids[]": profile_id,
            "text": caption,
            "media[video]": video_url,
            "now": "true" if now else "false",
        }
        if title:
            payload["media[title]"] = title

        result = self._request("POST", "/updates/create.json", data=payload)
        logger.info("Scheduled video on Buffer profile %s.", profile_id)
        return result
