"""Dry-run-first, organization-scoped Shelf participant data purge."""

import argparse
from datetime import datetime, timezone
import json
import os
from uuid import UUID

from sightline.shelf.retention import purge_participant_data


def parse_cutoff(value: str) -> datetime:
    try:
        cutoff = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "cutoff must be an ISO-8601 timestamp with a timezone"
        ) from exc
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise argparse.ArgumentTypeError("cutoff must include a timezone")
    cutoff = cutoff.astimezone(timezone.utc)
    if cutoff > datetime.now(timezone.utc):
        raise argparse.ArgumentTypeError("cutoff cannot be in the future")
    return cutoff


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preview or apply deletion of expired Shelf participant records. "
            "A dry run is the default."
        )
    )
    parser.add_argument("--organization-id", required=True, type=UUID)
    parser.add_argument("--before", required=True, type=parse_cutoff)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the purge after a reviewed dry run.",
    )
    args = parser.parse_args(argv)

    dsn = os.getenv("SHELF_RETENTION_DATABASE_URL")
    if not dsn:
        parser.error("SHELF_RETENTION_DATABASE_URL is required")

    audit = None
    if args.apply:
        audit_path = os.getenv("SIGHTLINE_AUDIT")
        if not audit_path:
            parser.error("SIGHTLINE_AUDIT is required when --apply is used")
        from sightline.privacy.audit import AuditLog

        audit = AuditLog(audit_path)
        audit.append(
            "retention-operator",
            "shelf.retention.purge_requested",
            {
                "organization_id": str(args.organization_id),
                "before": args.before.isoformat(),
            },
        )

    import psycopg

    try:
        with psycopg.connect(dsn, connect_timeout=4) as connection:
            counts = purge_participant_data(
                connection,
                args.organization_id,
                args.before,
                apply=args.apply,
            )
    except psycopg.Error as exc:
        sqlstate = exc.sqlstate or "unknown"
        raise SystemExit(
            f"Shelf retention database operation failed (SQLSTATE {sqlstate})."
        ) from exc

    if audit is not None:
        try:
            audit.append(
                "retention-operator",
                "shelf.retention.purge_completed",
                {
                    "organization_id": str(args.organization_id),
                    "before": args.before.isoformat(),
                    "deleted_counts": counts,
                },
            )
        except OSError as exc:
            raise RuntimeError(
                "Purge committed, but its completion event could not be audited"
            ) from exc

    print(
        json.dumps(
            {
                "mode": "applied" if args.apply else "dry_run",
                "organization_id": str(args.organization_id),
                "before": args.before.isoformat(),
                "counts": counts,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
