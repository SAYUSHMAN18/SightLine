"""Explicit, tenant-scoped deletion of expired Shelf participant records."""

from datetime import datetime, timezone
from uuid import UUID


def purge_participant_data(
    connection,
    organization_id: UUID,
    cutoff: datetime,
    *,
    apply: bool,
) -> dict[str, int]:
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("Retention cutoff must include a timezone")
    cutoff = cutoff.astimezone(timezone.utc)
    organization_id = UUID(str(organization_id))

    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config('shelf.organization_id', %s, true)",
            (str(organization_id),),
        )
        cursor.execute(
            """
            CREATE TEMP TABLE retention_sessions ON COMMIT DROP AS
            SELECT id, invitation_id, consent_id
            FROM shelf.participant_sessions
            WHERE organization_id = %s
              AND status <> 'in_progress'
              AND COALESCE(ended_at, started_at, created_at) < %s
              AND (
                  invitation_id IS NULL
                  OR EXISTS (
                      SELECT 1 FROM shelf.participant_invitations i
                      WHERE i.id = participant_sessions.invitation_id
                        AND (i.expires_at <= now() OR i.revoked_at IS NOT NULL)
                  )
              )
            """,
            (str(organization_id), cutoff),
        )
        cursor.execute(
            """
            CREATE TEMP TABLE retention_invitations ON COMMIT DROP AS
            SELECT i.id, i.participant_id
            FROM shelf.participant_invitations i
            WHERE i.organization_id = %s
              AND (
                EXISTS (
                    SELECT 1 FROM retention_sessions s
                    WHERE s.invitation_id = i.id
                )
                OR (
                    i.expires_at < %s
                    AND NOT EXISTS (
                        SELECT 1 FROM shelf.participant_sessions s
                        WHERE s.organization_id = i.organization_id
                          AND s.invitation_id = i.id
                          AND NOT EXISTS (
                              SELECT 1 FROM retention_sessions old
                              WHERE old.id = s.id
                          )
                    )
                )
              )
            """,
            (str(organization_id), cutoff),
        )
        cursor.execute(
            """
            CREATE TEMP TABLE retention_consents ON COMMIT DROP AS
            SELECT c.id, c.participant_id
            FROM shelf.consent_records c
            WHERE c.organization_id = %s
              AND (
                EXISTS (
                    SELECT 1 FROM retention_sessions s
                    WHERE s.consent_id = c.id
                )
                OR (
                    c.accepted_at < %s
                    AND NOT EXISTS (
                        SELECT 1 FROM shelf.participant_sessions s
                        WHERE s.organization_id = c.organization_id
                          AND s.consent_id = c.id
                          AND NOT EXISTS (
                              SELECT 1 FROM retention_sessions old
                              WHERE old.id = s.id
                          )
                    )
                )
              )
            """,
            (str(organization_id), cutoff),
        )
        cursor.execute(
            """
            CREATE TEMP TABLE retention_participants ON COMMIT DROP AS
            SELECT p.id
            FROM shelf.participants p
            WHERE p.organization_id = %s
              AND p.created_at < %s
              AND NOT EXISTS (
                  SELECT 1 FROM shelf.participant_sessions s
                  WHERE s.organization_id = p.organization_id
                    AND s.participant_id = p.id
                    AND NOT EXISTS (
                        SELECT 1 FROM retention_sessions old
                        WHERE old.id = s.id
                    )
              )
              AND NOT EXISTS (
                  SELECT 1 FROM shelf.participant_invitations i
                  WHERE i.organization_id = p.organization_id
                    AND i.participant_id = p.id
                    AND NOT EXISTS (
                        SELECT 1 FROM retention_invitations old
                        WHERE old.id = i.id
                    )
              )
              AND NOT EXISTS (
                  SELECT 1 FROM shelf.consent_records c
                  WHERE c.organization_id = p.organization_id
                    AND c.participant_id = p.id
                    AND NOT EXISTS (
                        SELECT 1 FROM retention_consents old
                        WHERE old.id = c.id
                    )
              )
            """,
            (str(organization_id), cutoff),
        )

        counts = {}
        for name, table in (
            ("gaze_events", "retention_sessions"),
            ("shopping_clicks", "retention_sessions"),
            ("participant_sessions", "retention_sessions"),
            ("participant_invitations", "retention_invitations"),
            ("consent_records", "retention_consents"),
            ("participants", "retention_participants"),
        ):
            if name in {"gaze_events", "shopping_clicks"}:
                cursor.execute(
                    f"""
                    SELECT count(*) FROM shelf.{name} child
                    WHERE child.organization_id = %s
                      AND EXISTS (
                          SELECT 1 FROM {table} target
                          WHERE target.id = child.session_id
                      )
                    """,
                    (str(organization_id),),
                )
            else:
                cursor.execute(f"SELECT count(*) FROM {table}")
            counts[name] = cursor.fetchone()[0]

        if apply:
            for table in ("gaze_events", "shopping_clicks"):
                cursor.execute(
                    f"""
                    DELETE FROM shelf.{table} child
                    WHERE child.organization_id = %s
                      AND EXISTS (
                          SELECT 1 FROM retention_sessions target
                          WHERE target.id = child.session_id
                      )
                    """,
                    (str(organization_id),),
                )
            for table, targets in (
                ("participant_sessions", "retention_sessions"),
                ("participant_invitations", "retention_invitations"),
                ("consent_records", "retention_consents"),
                ("participants", "retention_participants"),
            ):
                cursor.execute(
                    f"""
                    DELETE FROM shelf.{table} parent
                    WHERE parent.organization_id = %s
                      AND EXISTS (
                          SELECT 1 FROM {targets} target
                          WHERE target.id = parent.id
                      )
                    """,
                    (str(organization_id),),
                )
    return counts
