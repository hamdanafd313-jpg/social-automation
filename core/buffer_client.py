"""Buffer GraphQL API client (https://api.buffer.com) with quota and queue-size enforcement."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from core.quota import DEFAULT_QUOTA_PATH, record_request, require_quota

load_dotenv()

logger = logging.getLogger(__name__)

BUFFER_GRAPHQL_URL = "https://api.buffer.com"
MAX_QUEUE_SIZE = 10

QUERY_ORGANIZATIONS = """
query GetOrganizations {
  account {
    organizations {
      id
      name
    }
  }
}
"""

QUERY_CHANNELS = """
query GetChannels($organizationId: OrganizationId!) {
  channels(input: { organizationId: $organizationId }) {
    id
    name
    service
  }
}
"""

QUERY_SCHEDULED_POSTS = """
query GetScheduledPosts($organizationId: OrganizationId!, $channelIds: [ChannelId!]) {
  posts(
    input: {
      organizationId: $organizationId
      filter: { status: [scheduled], channelIds: $channelIds }
    }
  ) {
    edges {
      node {
        id
      }
    }
  }
}
"""

MUTATION_CREATE_POST = """
mutation CreatePost($input: CreatePostInput!) {
  createPost(input: $input) {
    ... on PostActionSuccess {
      post {
        id
        text
        dueAt
        status
      }
    }
    ... on MutationError {
      message
    }
  }
}
"""


class BufferAPIError(RuntimeError):
    """Raised when the Buffer GraphQL API returns an error."""


def next_posting_slot(
    slots_utc: list[str] | tuple[str, ...],
    now: datetime | None = None,
) -> str:
    """Return the next upcoming ISO-8601 UTC posting slot from HH:MM strings."""
    ref = now or datetime.now(timezone.utc)
    if not slots_utc:
        return (ref + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    candidates: list[datetime] = []
    for day_offset in (0, 1):
        day = ref + timedelta(days=day_offset)
        for slot in slots_utc:
            hour_s, min_s = slot.strip().split(":")
            dt = day.replace(hour=int(hour_s), minute=int(min_s), second=0, microsecond=0)
            if dt > ref + timedelta(minutes=5):
                candidates.append(dt)
    chosen = min(candidates)
    return chosen.strftime("%Y-%m-%dT%H:%M:%S.000Z")


class BufferClient:
    """Client for Buffer's GraphQL API respecting monthly and queue limits."""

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
        self._org_id_cache: str | None = None

    def _graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {"query": query}
        if variables is not None:
            payload["variables"] = variables

        for attempt in range(self.max_retries):
            require_quota(cost=1, path=self.quota_path)
            resp = requests.post(
                BUFFER_GRAPHQL_URL,
                headers=headers,
                json=payload,
                timeout=30,
            )
            record_request(cost=1, path=self.quota_path)

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                wait_s = self.backoff_base ** attempt
                logger.warning("Buffer API returned %s; retrying in %.1fs", resp.status_code, wait_s)
                time.sleep(wait_s)
                continue

            resp.raise_for_status()
            body = resp.json()
            if body.get("errors"):
                raise BufferAPIError(f"Buffer GraphQL error: {body['errors']}")
            return body.get("data", {})

        raise RuntimeError(f"Buffer API request failed after {self.max_retries} attempts.")

    def _get_organization_id(self) -> str:
        if self._org_id_cache:
            return self._org_id_cache
        data = self._graphql(QUERY_ORGANIZATIONS)
        orgs = data.get("account", {}).get("organizations", [])
        if not orgs:
            raise BufferAPIError("No Buffer organizations found for this account.")
        self._org_id_cache = str(orgs[0]["id"])
        return self._org_id_cache

    def list_channels(self) -> list[dict[str, Any]]:
        """List connected Buffer channels with id, name, and service."""
        org_id = self._get_organization_id()
        data = self._graphql(QUERY_CHANNELS, {"organizationId": org_id})
        channels = data.get("channels", [])
        return channels if isinstance(channels, list) else []

    def count_queued_posts(self, profile_id: str) -> int:
        """Return the number of scheduled/queued posts for a Buffer channel."""
        org_id = self._get_organization_id()
        data = self._graphql(
            QUERY_SCHEDULED_POSTS,
            {"organizationId": org_id, "channelIds": [profile_id]},
        )
        edges = data.get("posts", {}).get("edges", [])
        return len(edges) if isinstance(edges, list) else 0

    def publish_video(
        self,
        profile_id: str,
        video_url: str,
        caption: str,
        title: str = "",
        now: bool = False,
        due_at: str | None = None,
        service: str = "",
        category_id: str = "25",
        is_ai_generated: bool = False,
    ) -> dict[str, Any]:
        """Queue or publish a video to a Buffer channel, skipping if queue is full."""
        queued = self.count_queued_posts(profile_id)
        if queued >= self.max_queue_size:
            logger.warning(
                "Skipping Buffer post for channel %s: queue full (%d/%d).",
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

        resolved_service = service.lower()
        if not resolved_service:
            for ch in self.list_channels():
                if ch.get("id") == profile_id:
                    resolved_service = str(ch.get("service", "")).lower()
                    break

        mode = "shareNow" if now else ("customScheduled" if due_at else "addToQueue")
        post_input: dict[str, Any] = {
            "channelId": profile_id,
            "text": caption,
            "schedulingType": "automatic",
            "mode": mode,
            "assets": [{"video": {"url": video_url}}],
        }
        if due_at and not now:
            post_input["dueAt"] = due_at
        if resolved_service == "youtube":
            post_input["metadata"] = {
                "youtube": {
                    "title": (title or caption)[:99].strip(),
                    "categoryId": category_id,
                    "type": "short",
                    "privacy": "public",
                    "madeForKids": False,
                    "isAiGenerated": is_ai_generated,
                }
            }
        elif resolved_service == "facebook":
            post_input["metadata"] = {
                "facebook": {
                    "type": "reel",
                }
            }

        data = self._graphql(MUTATION_CREATE_POST, {"input": post_input})
        result = data.get("createPost", {})
        if "message" in result:
            raise BufferAPIError(f"Buffer createPost failed: {result['message']}")
        logger.info("Scheduled video on Buffer channel %s.", profile_id)
        return result
