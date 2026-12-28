import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from unittest.mock import Mock
from uuid import uuid4

import pytest

from scripts.purge_shelf_retention import main, parse_cutoff
from sightline.shelf.retention import purge_participant_data


class FakeCursor:
    def __init__(self):
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, statement, parameters=()):
        self.statements.append((statement, parameters))

    def fetchone(self):
        return (0,)


def test_parse_cutoff_requires_timezone_and_normalizes_to_utc():
    assert parse_cutoff("2026-12-28T12:00:00+05:30") == datetime(
        2026, 12, 28, 6, 30, tzinfo=timezone.utc
    )

    with pytest.raises(argparse.ArgumentTypeError, match="timezone"):
        parse_cutoff("2026-12-28T12:00:00")


def test_retention_dry_run_only_builds_targets_and_counts():
    cursor = FakeCursor()
    connection = Mock()
    connection.cursor.return_value = cursor
    organization_id = uuid4()
    cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc)

    counts = purge_participant_data(
        connection, organization_id, cutoff, apply=False
    )

    assert set(counts) == {
        "gaze_events",
        "shopping_clicks",
        "participant_sessions",
        "participant_invitations",
        "consent_records",
        "participants",
    }
    assert not any(
        statement.lstrip().upper().startswith("DELETE")
        for statement, _ in cursor.statements
    )


def test_retention_apply_deletes_in_foreign_key_order():
    cursor = FakeCursor()
    connection = Mock()
    connection.cursor.return_value = cursor

    purge_participant_data(
        connection,
        uuid4(),
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        apply=True,
    )

    deletes = [
        statement.split("WHERE", 1)[0]
        .strip()
        .lower()
        .replace(" child", "")
        .replace(" parent", "")
        for statement, _ in cursor.statements
        if statement.lstrip().upper().startswith("DELETE")
    ]
    assert deletes == [
        "delete from shelf.gaze_events",
        "delete from shelf.shopping_clicks",
        "delete from shelf.participant_sessions",
        "delete from shelf.participant_invitations",
        "delete from shelf.consent_records",
        "delete from shelf.participants",
    ]


def test_retention_apply_requires_database_and_audit_configuration(monkeypatch):
    monkeypatch.delenv("SHELF_RETENTION_DATABASE_URL", raising=False)
    monkeypatch.delenv("SIGHTLINE_AUDIT", raising=False)

    with pytest.raises(SystemExit) as missing_database:
        main(
            [
                "--organization-id",
                str(uuid4()),
                "--before",
                "2026-01-01T00:00:00Z",
                "--apply",
            ]
        )
    assert missing_database.value.code == 2

    monkeypatch.setenv("SHELF_RETENTION_DATABASE_URL", "postgresql://unread@localhost/db")
    with pytest.raises(SystemExit) as missing_audit:
        main(
            [
                "--organization-id",
                str(uuid4()),
                "--before",
                "2026-01-01T00:00:00Z",
                "--apply",
            ]
        )
    assert missing_audit.value.code == 2


@pytest.mark.skipif(
    not os.getenv("SHELF_RETENTION_TEST_ADMIN_DSN")
    or not os.getenv("SHELF_RETENTION_TEST_DSN"),
    reason="requires disposable PostgreSQL owner and RLS maintenance roles",
)
def test_retention_postgres_dry_run_and_apply():
    import psycopg

    from sightline.shelf.retention import purge_participant_data

    admin_dsn = os.environ["SHELF_RETENTION_TEST_ADMIN_DSN"]
    maintenance_dsn = os.environ["SHELF_RETENTION_TEST_DSN"]
    organization_id = uuid4()
    study_id = uuid4()
    product_id = uuid4()
    participant_id = uuid4()
    invitation_id = uuid4()
    active_invitation_id = uuid4()
    consent_id = uuid4()
    session_id = uuid4()
    old = datetime.now(timezone.utc) - timedelta(days=30)
    cutoff = datetime.now(timezone.utc) - timedelta(days=10)
    digest = hashlib.sha256(uuid4().bytes).digest()
    now = datetime.now(timezone.utc)

    try:
        with psycopg.connect(admin_dsn) as connection:
            connection.execute(
                "INSERT INTO shelf.organizations (id, slug, name) VALUES (%s,%s,%s)",
                (organization_id, "t-" + uuid4().hex, "Retention test"),
            )
            connection.execute(
                "INSERT INTO shelf.studies (id, organization_id, name, quality_policy) "
                "VALUES (%s,%s,'Retention test','{}'::jsonb)",
                (study_id, organization_id),
            )
            connection.execute(
                "INSERT INTO shelf.products (id, organization_id, name) VALUES (%s,%s,'Test pack')",
                (product_id, organization_id),
            )
            connection.execute(
                "INSERT INTO shelf.study_products "
                "(organization_id, study_id, product_id, position) VALUES (%s,%s,%s,1)",
                (organization_id, study_id, product_id),
            )
            connection.execute(
                "INSERT INTO shelf.participants (id, organization_id, study_id, created_at) "
                "VALUES (%s,%s,%s,%s)",
                (participant_id, organization_id, study_id, old),
            )
            connection.execute(
                """INSERT INTO shelf.consent_records
                (id, organization_id, study_id, participant_id, consent_version,
                 adult_confirmed, accepted_at)
                VALUES (%s,%s,%s,%s,'retention-test-1',true,%s)""",
                (consent_id, organization_id, study_id, participant_id, old),
            )
            connection.execute(
                """INSERT INTO shelf.participant_invitations
                (id, organization_id, study_id, participant_id, token_digest,
                 expires_at, accepted_at, shelf_snapshot, revision, created_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,'retention-test',%s)""",
                (
                    invitation_id,
                    organization_id,
                    study_id,
                    participant_id,
                    digest,
                    old + timedelta(days=7),
                    old,
                    json.dumps({"test": True}),
                    old,
                ),
            )
            connection.execute(
                """INSERT INTO shelf.participant_invitations
                (id, organization_id, study_id, token_digest, expires_at, created_at)
                VALUES (%s,%s,%s,%s,%s,%s)""",
                (
                    active_invitation_id,
                    organization_id,
                    study_id,
                    hashlib.sha256(uuid4().bytes).digest(),
                    now + timedelta(days=1),
                    now,
                ),
            )
            connection.execute(
                """INSERT INTO shelf.participant_sessions
                (id, organization_id, study_id, participant_id, consent_id,
                 invitation_id, status, started_at, ended_at, created_at,
                 selection, elapsed_ms, recalled_brand)
                VALUES (%s,%s,%s,%s,%s,%s,'completed',%s,%s,%s,%s,1000,'Test')""",
                (
                    session_id,
                    organization_id,
                    study_id,
                    participant_id,
                    consent_id,
                    invitation_id,
                    old,
                    old + timedelta(minutes=1),
                    old,
                    product_id,
                ),
            )
            connection.execute(
                """INSERT INTO shelf.gaze_events
                (organization_id, study_id, session_id, schema_version, sequence,
                 capture_time_ms, inference_time_ms, tracking_status, model_version,
                 device_profile, invalid_reason)
                VALUES (%s,%s,%s,'1.0',1,0,0,'invalid','test','test','no_face')""",
                (organization_id, study_id, session_id),
            )
            connection.execute(
                """INSERT INTO shelf.shopping_clicks
                (organization_id, study_id, session_id, product_id,
                 idempotency_key, capture_time_ms)
                VALUES (%s,%s,%s,%s,%s,1000)""",
                (organization_id, study_id, session_id, product_id, uuid4()),
            )

        with psycopg.connect(maintenance_dsn) as connection:
            preview = purge_participant_data(
                connection, organization_id, cutoff, apply=False
            )
        assert preview == {
            "gaze_events": 1,
            "shopping_clicks": 1,
            "participant_sessions": 1,
            "participant_invitations": 1,
            "consent_records": 1,
            "participants": 1,
        }

        with psycopg.connect(maintenance_dsn) as connection:
            deleted = purge_participant_data(
                connection, organization_id, cutoff, apply=True
            )
        assert deleted == preview

        with psycopg.connect(admin_dsn) as connection:
            assert connection.execute(
                "SELECT 1 FROM shelf.participant_invitations WHERE id=%s",
                (active_invitation_id,),
            ).fetchone()
            for table in (
                "gaze_events",
                "shopping_clicks",
                "participant_sessions",
                "participant_invitations",
                "consent_records",
                "participants",
            ):
                count = connection.execute(
                    f"SELECT count(*) FROM shelf.{table} WHERE organization_id=%s",
                    (organization_id,),
                ).fetchone()[0]
                assert count == (1 if table == "participant_invitations" else 0), table
    finally:
        with psycopg.connect(admin_dsn) as connection:
            for table in (
                "gaze_events",
                "shopping_clicks",
                "participant_sessions",
                "participant_invitations",
                "consent_records",
                "participants",
                "study_products",
                "products",
                "studies",
            ):
                connection.execute(
                    f"DELETE FROM shelf.{table} WHERE organization_id=%s",
                    (organization_id,),
                )
            connection.execute(
                "DELETE FROM shelf.organizations WHERE id=%s", (organization_id,)
            )
