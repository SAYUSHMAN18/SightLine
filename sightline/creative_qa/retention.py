"""Tenant-scoped Creative QA retention deletion."""

from datetime import datetime, timezone
from uuid import UUID


def purge_creative_data(connection, organization_id, cutoff, store, *, apply=False):
    cutoff = cutoff.astimezone(timezone.utc)
    organization_id = UUID(str(organization_id))
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config('shelf.organization_id', %s, true)",
            (str(organization_id),),
        )
        cursor.execute(
            """SELECT version,bytes,sha256 FROM creative.exports
               WHERE org=%s AND created_at<%s ORDER BY version""",
            (str(organization_id), cutoff),
        )
        exports = cursor.fetchall()
        cursor.execute(
            """SELECT id,media_type FROM creative.product_references
               WHERE org=%s AND created_at<%s ORDER BY id""",
            (str(organization_id), cutoff),
        )
        references = cursor.fetchall()
        counts = {
            "exports": len(exports),
            "product_references": len(references),
            "bytes": sum(int(row["bytes"]) for row in exports),
        }
        if not apply:
            return counts

        export_versions = [row["version"] for row in exports]
        reference_ids = [{"id": row["id"], "media_type": row["media_type"]} for row in references]
        for version in export_versions:
            cursor.execute(
                "DELETE FROM creative.jobs WHERE org=%s AND version=%s",
                (str(organization_id), version),
            )
            cursor.execute(
                "DELETE FROM creative.exports WHERE org=%s AND version=%s",
                (str(organization_id), version),
            )
        for reference in reference_ids:
            cursor.execute(
                "DELETE FROM creative.product_references WHERE org=%s AND id=%s",
                (str(organization_id), reference["id"]),
            )
        store.delete_campaign(
            organization_id,
            export_versions,
            reference_ids,
        )
        return counts
