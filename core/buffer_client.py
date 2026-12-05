"""Buffer GraphQL API client (https://api.buffer.com) with immediate/queue modes and quota guard."""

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
from core.storage import read_state, write_state

load_dotenv()

logger = logging.getLogger(__name__)

BUFFER_GRAPHQL_URL = "https://api.buffer.com"
MAX_QUEUE_SIZE = 10
FAILED_POSTS_PATH = Path("state/failed_posts.json")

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

QUERY_CHANNEL_POSTS = """
query GetChannelPosts($organizationId: OrganizationId!, $channelIds: [ChannelId!]) {
  posts(
    first: 10
    input: {
      organizationId: $organizationId
      filter: { channelIds: $channelIds }
      sort: [{ field: createdAt, direction: desc }]
    }
  ) {
    edges {
      node {
        id
        status
        sentAt
        externalLink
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
        externalLink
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


def _record_failed_post(
    entry: dict[str, Any],
    failed_path: str | Path = FAILED_POSTS_PATH,
) -> None:
    items = read_state(failed_path, default=[])
    if not isinstance(items, list):
        items = []
    items.append(entry)
    write_state(failed_path, items)


class BufferClient:
    """Client for Buffer's GraphQL API respecting monthly quota and publish modes."""

    def __init__(
        self,
        token: str | None = None,
        quota_path: str | Path = DEFAULT_QUOTA_PATH,
        failed_posts_path: str | Path = FAILED_POSTS_PATH,
        max_queue_size: int = MAX_QUEUE_SIZE,
        max_retries: int = 3,
        backoff_base: float = 2.0,
    ) -> None:
        self.token = token or os.getenv("BUFFER_TOKEN", "")
        if not self.token:
            raise ValueError("BUFFER_TOKEN is required.")
        self.quota_path = Path(quota_path)
        self.failed_posts_path = Path(failed_posts_path)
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

    def get_post_status(self, post_id: str, channel_id: str) -> dict[str, Any]:
        """Check post status and externalLink via Buffer's posts query."""
        try:
            org_id = self._get_organization_id()
            data = self._graphql(
                QUERY_CHANNEL_POSTS,
                {"organizationId": org_id, "channelIds": [channel_id]},
            )
            for edge in data.get("posts", {}).get("edges", []):
                node = edge.get("node", {})
                if node.get("id") == post_id:
                    return {
                        "id": post_id,
                        "status": node.get("status", "unknown"),
                        "external_link": node.get("externalLink"),
                        "sent_at": node.get("sentAt"),
                    }
        except Exception as exc:
            logger.warning("Could not query post status for %s: %s", post_id, exc)
        return {"id": post_id, "status": "unknown", "external_link": None}

    def publish(
        self,
        profile_id: str,
        video_url: str,
        caption: str,
        title: str = "",
        *,
        mode: str = "now",
        due_at: str | None = None,
        service: str = "",
        category_id: str = "25",
        is_ai_generated: bool = False,
    ) -> dict[str, Any]:
        """Publish a video immediately (mode='now' -> shareNow) or add to queue (mode='queue')."""
        normalized_mode = mode.strip().lower()
        if normalized_mode not in ("now", "queue"):
            raise ValueError(f"Unsupported publish mode '{mode}'. Use 'now' or 'queue'.")

        if normalized_mode == "queue":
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

        share_mode = (
            "shareNow"
            if normalized_mode == "now"
            else ("customScheduled" if due_at else "addToQueue")
        )
        post_input: dict[str, Any] = {
            "channelId": profile_id,
            "text": caption,
            "schedulingType": "automatic",
            "mode": share_mode,
            "assets": [{"video": {"url": video_url}}],
        }
        if normalized_mode == "queue" and due_at:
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

        attempts = 2 if normalized_mode == "now" else 1
        last_error = ""
        for attempt in range(attempts):
            try:
                data = self._graphql(MUTATION_CREATE_POST, {"input": post_input})
                result = data.get("createPost", {})
                if "message" in result:
                    raise BufferAPIError(f"Buffer createPost failed: {result['message']}")

                post = result.get("post", {})
                post_id = str(post.get("id", ""))
                status_info = (
                    self.get_post_status(post_id, profile_id)
                    if post_id
                    else {"status": post.get("status", "unknown"), "external_link": post.get("externalLink")}
                )
                raw_status = str(status_info.get("status") or post.get("status") or "unknown").lower()
                outcome = (
                    "published"
                    if raw_status == "sent"
                    else ("failed" if raw_status == "error" else raw_status)
                )
                external_link = status_info.get("external_link") or post.get("externalLink")
                logger.info(
                    "Buffer %s (%s) on channel %s -> status=%s link=%s",
                    share_mode,
                    post_id,
                    profile_id,
                    outcome,
                    external_link,
                )
                return {
                    **result,
                    "outcome": outcome,
                    "external_link": external_link,
                }
            except (BufferAPIError, requests.RequestException) as exc:
                last_error = str(exc)
                logger.error(
                    "Buffer %s attempt %d/%d failed for channel %s: %s",
                    share_mode,
                    attempt + 1,
                    attempts,
                    profile_id,
                    last_error,
                )
                if attempt < attempts - 1:
                    time.sleep(2.0)

        _record_failed_post(
            {
                "channel_id": profile_id,
                "service": resolved_service,
                "mode": normalized_mode,
                "title": title,
                "caption": caption,
                "video_url": video_url,
                "error": last_error,
                "failed_at": datetime.now(timezone.utc).isoformat(),
            },
            failed_path=self.failed_posts_path,
        )
        return {
            "failed": True,
            "outcome": "failed",
            "error": last_error,
            "external_link": None,
        }

    def publish_video(
        self,
        profile_id: str,
        video_url: str,
        caption: str,
        title: str = "",
        now: bool = True,
        due_at: str | None = None,
        service: str = "",
        category_id: str = "25",
        is_ai_generated: bool = False,
    ) -> dict[str, Any]:
        """Backward-compatible wrapper around `publish()`."""
        return self.publish(
            profile_id=profile_id,
            video_url=video_url,
            caption=caption,
            title=title,
            mode="now" if now else "queue",
            due_at=due_at,
            service=service,
            category_id=category_id,
            is_ai_generated=is_ai_generated,
        )
