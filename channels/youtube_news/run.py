"""CLI entry point for channels/youtube_news."""

from __future__ import annotations

import argparse
import json
import logging

from channels.youtube_news.channel import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YouTube AI News Shorts pipeline.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build videos without uploading or posting to Buffer.",
    )
    parser.add_argument(
        "--max-stories",
        type=int,
        default=5,
        help="Maximum number of story clusters to process (default: 5).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    results = run(dry_run=args.dry_run, max_stories=args.max_stories)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
