"""State JSON persistence and GitHub Release asset hosting."""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

STATE_DIR = Path("state")
GITHUB_API_BASE = "https://api.github.com"
DEFAULT_TAG_PREFIX = "media-"


def _resolve_state_path(name_or_path: str | Path) -> Path:
    path = Path(name_or_path)
    if len(path.parts) == 1 and not path.is_absolute():
        if not path.name.endswith(".json"):
            path = Path(f"{path.name}.json")
        return STATE_DIR / path
    return path


def read_state(name_or_path: str | Path, default: Any = None) -> Any:
    """Read a JSON state file, returning `default` if missing or invalid."""
    path = _resolve_state_path(name_or_path)
    if not path.exists():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read state %s: %s", path, exc)
        return {} if default is None else default


def write_state(name_or_path: str | Path, data: Any) -> Path:
    """Write data as formatted JSON to a state file."""
    path = _resolve_state_path(name_or_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _request_with_retry(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    max_retries: int = 3,
    backoff_base: float = 2.0,
    **kwargs: Any,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.request(method, url, headers=headers, timeout=60, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(backoff_base ** attempt)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_base ** attempt)
            else:
                raise
    raise RuntimeError(f"GitHub request failed: {last_exc}")


def upload_video_to_release(
    video_path: str | Path,
    *,
    repo: str | None = None,
    token: str | None = None,
    tag_name: str | None = None,
    release_name: str | None = None,
) -> str:
    """Upload a video file as a GitHub Release asset and return its public URL."""
    file_path = Path(video_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Video file not found: {file_path}")

    gh_token = token or os.getenv("GITHUB_TOKEN", "")
    gh_repo = repo or os.getenv("GITHUB_REPOSITORY", "")
    if not gh_token:
        raise ValueError("GITHUB_TOKEN is required to upload release assets.")
    if not gh_repo or "/" not in gh_repo:
        raise ValueError("GITHUB_REPOSITORY (owner/repo) is required.")

    headers = _github_headers(gh_token)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    tag = tag_name or f"{DEFAULT_TAG_PREFIX}{stamp}"
    name = release_name or f"Media {stamp}"

    create_url = f"{GITHUB_API_BASE}/repos/{gh_repo}/releases"
    release_resp = _request_with_retry(
        "POST",
        create_url,
        headers=headers,
        json={
            "tag_name": tag,
            "name": name,
            "body": "Automated temporary video asset for social posting (auto-deleted after 7 days).",
            "draft": False,
            "prerelease": False,
        },
    )
    release_data = release_resp.json()
    upload_url_template = release_data["upload_url"]
    upload_base = upload_url_template.split("{")[0]

    upload_headers = {
        **headers,
        "Content-Type": "video/mp4",
    }
    with file_path.open("rb") as fh:
        asset_resp = _request_with_retry(
            "POST",
            f"{upload_base}?name={file_path.name}",
            headers=upload_headers,
            data=fh,
        )
    asset_data = asset_resp.json()
    download_url = asset_data["browser_download_url"]
    logger.info("Uploaded %s to GitHub Release %s: %s", file_path.name, tag, download_url)
    return download_url


def is_release_expired(
    created_at_iso: str,
    max_age_days: int = 7,
    now: datetime | None = None,
) -> bool:
    """Return True if a release timestamp is older than `max_age_days`."""
    ref_now = now or datetime.now(timezone.utc)
    created_dt = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00"))
    return (ref_now - created_dt) > timedelta(days=max_age_days)


def cleanup_old_releases(
    max_age_days: int = 7,
    *,
    repo: str | None = None,
    token: str | None = None,
    tag_prefix: str = DEFAULT_TAG_PREFIX,
) -> list[str]:
    """Delete GitHub Releases (and their tags) older than `max_age_days`."""
    gh_token = token or os.getenv("GITHUB_TOKEN", "")
    gh_repo = repo or os.getenv("GITHUB_REPOSITORY", "")
    if not gh_token or not gh_repo:
        logger.warning("Skipping release cleanup: GITHUB_TOKEN or GITHUB_REPOSITORY missing.")
        return []

    headers = _github_headers(gh_token)
    list_url = f"{GITHUB_API_BASE}/repos/{gh_repo}/releases?per_page=100"
    resp = _request_with_retry("GET", list_url, headers=headers)
    releases = resp.json()

    deleted_tags: list[str] = []
    for rel in releases:
        tag = rel.get("tag_name", "")
        created_at = rel.get("created_at", "")
        if not tag.startswith(tag_prefix) or not created_at:
            continue
        if not is_release_expired(created_at, max_age_days=max_age_days):
            continue

        rel_id = rel["id"]
        _request_with_retry(
            "DELETE",
            f"{GITHUB_API_BASE}/repos/{gh_repo}/releases/{rel_id}",
            headers=headers,
        )
        try:
            _request_with_retry(
                "DELETE",
                f"{GITHUB_API_BASE}/repos/{gh_repo}/git/refs/tags/{tag}",
                headers=headers,
            )
        except requests.RequestException as exc:
            logger.warning("Deleted release %s but failed to delete tag %s: %s", rel_id, tag, exc)
        deleted_tags.append(tag)
        logger.info("Deleted expired GitHub release: %s", tag)

    return deleted_tags
