"""CLI entry point for channels/facebook_reels."""

from __future__ import annotations

import argparse
import json
import logging

from channels.facebook_reels.channel import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Facebook Reels pipeline.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build Reels without uploading or posting to Buffer.",
    )
    parser.add_argument(
        "--max-topics",
        type=int,
        default=None,
        help="Maximum number of new topics to process.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    results = run(dry_run=args.dry_run, max_topics=args.max_topics)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
