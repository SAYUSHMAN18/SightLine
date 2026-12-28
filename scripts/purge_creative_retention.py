"""Dry-run-first retention purge for Creative QA exports and references."""

import argparse
from datetime import datetime, timezone
import json
import os
from uuid import UUID

import psycopg

from sightline.creative_qa.jobs import connect
from sightline.creative_qa.retention import purge_creative_data
from sightline.creative_qa.storage import PrivateMedia


def parse_cutoff(value):
    cutoff = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if cutoff.tzinfo is None:
        raise argparse.ArgumentTypeError("cutoff must include a timezone")
    cutoff = cutoff.astimezone(timezone.utc)
    if cutoff > datetime.now(timezone.utc):
        raise argparse.ArgumentTypeError("cutoff cannot be in the future")
    return cutoff


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--organization-id", required=True, type=UUID)
    parser.add_argument("--before", required=True, type=parse_cutoff)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    dsn = os.getenv("CREATIVE_RETENTION_DATABASE_URL")
    root = os.getenv("CREATIVE_MEDIA_ROOT")
    if not dsn or not root:
        parser.error("Set CREATIVE_RETENTION_DATABASE_URL and CREATIVE_MEDIA_ROOT")
    with connect(dsn, args.organization_id) as db:
        counts = purge_creative_data(
            db,
            args.organization_id,
            args.before,
            PrivateMedia(root),
            apply=args.apply,
        )
    print(json.dumps({
        "mode": "applied" if args.apply else "dry_run",
        "organization_id": str(args.organization_id),
        "before": args.before.isoformat(),
        "counts": counts,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
