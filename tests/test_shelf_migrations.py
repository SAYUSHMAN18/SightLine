import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.check_shelf_database import (
    TENANT_TABLES,
    check_database,
    main as check_shelf_database_main,
)
from scripts.migrate_shelf import (
    MigrationError,
    apply_migrations,
    discover_migrations,
    main,
)


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, params=None, **kwargs):
        self.connection.executed.append((query, params))
        if query.startswith("SELECT version, checksum"):
            self.rows = list(self.connection.applied.items())
        elif query.startswith("INSERT INTO shelf.schema_migrations"):
            version, checksum = params
            self.connection.applied[version] = checksum

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self):
        self.applied = {}
        self.executed = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def test_migrations_apply_in_order_once_and_release_advisory_lock(tmp_path):
    (tmp_path / "0002_add_index.sql").write_text("CREATE INDEX test_idx;", encoding="utf-8")
    (tmp_path / "0001_initial.sql").write_text("CREATE TABLE test_table (id int);", encoding="utf-8")
    connection = FakeConnection()

    assert discover_migrations(tmp_path) == (
        ("0001", tmp_path / "0001_initial.sql"),
        ("0002", tmp_path / "0002_add_index.sql"),
    )
    assert apply_migrations(connection, tmp_path) == ("0001", "0002")
    assert apply_migrations(connection, tmp_path) == ()
    assert len(connection.applied) == 2
    assert sum("pg_advisory_unlock" in query for query, _ in connection.executed) == 2


def test_applied_migration_checksum_cannot_be_changed(tmp_path):
    migration = tmp_path / "0001_initial.sql"
    migration.write_text("CREATE TABLE test_table (id int);", encoding="utf-8")
    connection = FakeConnection()
    apply_migrations(connection, tmp_path)
    migration.write_text("DROP TABLE test_table;", encoding="utf-8")

    with pytest.raises(MigrationError, match="was modified"):
        apply_migrations(connection, tmp_path)


def test_migration_discovery_rejects_unversioned_sql_files(tmp_path):
    (tmp_path / "initial.sql").write_text("SELECT 1;", encoding="utf-8")

    with pytest.raises(MigrationError, match="Invalid migration filename"):
        discover_migrations(tmp_path)


def test_migration_discovery_requires_at_least_one_migration(tmp_path):
    with pytest.raises(MigrationError, match="No SQL migrations found"):
        discover_migrations(tmp_path)


def test_migration_cli_fails_explicitly_without_database_url(monkeypatch, capsys):
    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.delenv("SHELF_DATABASE_URL", raising=False)

    assert main() == 2
    assert "SHELF_DATABASE_URL is required" in capsys.readouterr().err


def test_database_check_cli_requires_application_database_url(monkeypatch, capsys):
    monkeypatch.delenv("SHELF_DATABASE_URL", raising=False)

    with pytest.raises(SystemExit) as result:
        check_shelf_database_main([])

    assert result.value.code == 2
    assert "SHELF_DATABASE_URL must contain the application-role URL" in (
        capsys.readouterr().err
    )


def test_database_check_cli_reports_success_without_echoing_database_url(
    monkeypatch, capsys
):
    import scripts.check_shelf_database as database_check

    dsn = "postgresql://test-secret@localhost/shelf"
    monkeypatch.setenv("SHELF_DATABASE_URL", dsn)
    monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(Error=Exception))
    monkeypatch.setattr(database_check, "check_database", lambda value: None)

    assert check_shelf_database_main([]) == 0
    output = capsys.readouterr().out
    assert "are valid" in output
    assert dsn not in output


def test_database_check_cli_reports_schema_failures_without_url(
    monkeypatch, capsys
):
    import scripts.check_shelf_database as database_check

    monkeypatch.setenv("SHELF_DATABASE_URL", "postgresql://test-secret@localhost/shelf")
    monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(Error=Exception))
    monkeypatch.setattr(
        database_check,
        "check_database",
        lambda value: (_ for _ in ()).throw(
            ValueError("Tenant row-level security is not forced")
        ),
    )

    assert check_shelf_database_main([]) == 1
    error = capsys.readouterr().err
    assert "Tenant row-level security is not forced" in error
    assert "test-secret" not in error


@pytest.mark.parametrize(
    ("weaken_sql", "restore_sql", "message"),
    (
        (
            "ALTER TABLE shelf.participants NO FORCE ROW LEVEL SECURITY",
            "ALTER TABLE shelf.participants FORCE ROW LEVEL SECURITY",
            "enabled and forced",
        ),
        (
            "ALTER POLICY organization_scope ON shelf.participants "
            "USING (true) WITH CHECK (true)",
            "ALTER POLICY organization_scope ON shelf.participants "
            "USING (organization_id = shelf.current_organization_id()) "
            "WITH CHECK (organization_id = shelf.current_organization_id())",
            "policies are missing or altered",
        ),
    ),
)
@pytest.mark.skipif(
    not os.getenv("SHELF_TEST_DSN")
    or not os.getenv("SHELF_DATABASE_ADMIN_DSN"),
    reason="requires disposable PostgreSQL application and owner roles",
)
def test_database_check_rejects_rls_drift(weaken_sql, restore_sql, message):
    import psycopg

    app_dsn = os.environ["SHELF_TEST_DSN"]
    admin_dsn = os.environ["SHELF_DATABASE_ADMIN_DSN"]
    with psycopg.connect(admin_dsn) as connection:
        connection.execute(weaken_sql)
    try:
        with pytest.raises(ValueError, match=message):
            check_database(app_dsn)
    finally:
        with psycopg.connect(admin_dsn) as connection:
            connection.execute(restore_sql)


def test_core_migration_has_tenant_rls_and_no_camera_frame_storage():
    migration = Path(__file__).resolve().parents[1] / (
        "sightline/shelf/migrations/0001_core_schema.sql"
    )
    sql = "\n".join(p.read_text(encoding="utf-8").lower() for p in sorted(migration.parent.glob("*.sql")))

    for table in TENANT_TABLES:
        assert f"alter table shelf.{table} enable row level security" in sql
        assert f"alter table shelf.{table} force row level security" in sql
    assert "camera_frame" not in sql
    assert "image_object_key" in sql


def test_customer_account_migration_links_membership_to_validated_accounts():
    migration = Path(__file__).resolve().parents[1] / (
        "sightline/shelf/migrations/0002_customer_accounts.sql"
    )
    sql = migration.read_text(encoding="utf-8").lower()

    assert "create table shelf.customer_accounts" in sql
    assert "identity_issuer" in sql
    assert "identity_subject" in sql
    assert "organization_members_account_fk" in sql


def test_local_pilot_grants_fieldwork_tables_to_application_role():
    launcher = Path(__file__).resolve().parents[1] / "scripts/local_shelf.py"
    source = launcher.read_text(encoding="utf-8")

    for table in (
        "shelf.organizations",
        "shelf.product_aois",
        "shelf.participant_invitations",
        "shelf.participant_sessions",
    ):
        assert table in source
    assert "shelf.gaze_events TO shelf_app" not in source
    assert "GRANT SELECT (session_id, idempotency_key), INSERT " in source
    assert "ON shelf.shopping_clicks TO shelf_app" in source
