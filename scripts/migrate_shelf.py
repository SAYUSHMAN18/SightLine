"""Apply the ordered PostgreSQL migrations for SightLine Shelf."""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

MIGRATIONS_DIR = (
    Path(__file__).resolve().parents[1] / "sightline" / "shelf" / "migrations"
)
MIGRATION_NAME = re.compile(r"^(?P<version>[0-9]{4})_[a-z0-9_]+\.sql$")
ADVISORY_LOCK_ID = 1_462_095_201


class MigrationError(RuntimeError):
    pass


def discover_migrations(migrations_dir: Path) -> tuple[tuple[str, Path], ...]:
    paths = sorted(migrations_dir.glob("*.sql"))
    migrations = []
    seen_versions: set[str] = set()
    for path in paths:
        match = MIGRATION_NAME.fullmatch(path.name)
        if match is None:
            raise MigrationError(f"Invalid migration filename: {path.name}")
        version = match.group("version")
        if version in seen_versions:
            raise MigrationError(f"Duplicate migration version: {version}")
        seen_versions.add(version)
        migrations.append((version, path))
    if not migrations:
        raise MigrationError(f"No SQL migrations found in {migrations_dir}")
    return tuple(migrations)


def apply_migrations(connection, migrations_dir: Path = MIGRATIONS_DIR, *, schema="shelf") -> tuple[str, ...]:
    locks = {"shelf": ADVISORY_LOCK_ID, "creative": ADVISORY_LOCK_ID + 1}
    lock_id = locks[schema]
    migrations = discover_migrations(migrations_dir)
    lock_acquired = False
    newly_applied = []
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_advisory_lock(%s)", (lock_id,))
            lock_acquired = True
            cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {schema}.schema_migrations (
                    version text PRIMARY KEY,
                    checksum char(64) NOT NULL,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
        connection.commit()

        with connection.cursor() as cursor:
            cursor.execute(f"SELECT version, checksum FROM {schema}.schema_migrations")
            applied = dict(cursor.fetchall())

        for version, path in migrations:
            sql = path.read_text(encoding="utf-8")
            checksum = hashlib.sha256(sql.encode("utf-8")).hexdigest()
            previous_checksum = applied.get(version)
            if previous_checksum is not None:
                if previous_checksum.strip() != checksum:
                    raise MigrationError(
                        f"Applied migration {path.name} was modified; add a new migration instead"
                    )
                continue

            try:
                with connection.cursor() as cursor:
                    cursor.execute(sql, prepare=False)
                    cursor.execute(
                        f"INSERT INTO {schema}.schema_migrations (version, checksum) VALUES (%s, %s)",
                        (version, checksum),
                    )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            newly_applied.append(version)
        return tuple(newly_applied)
    finally:
        if lock_acquired:
            connection.rollback()
            with connection.cursor() as cursor:
                cursor.execute("SELECT pg_advisory_unlock(%s)", (lock_id,))
            connection.commit()


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    dsn = os.environ.get("SHELF_DATABASE_URL", "").strip()
    if not dsn:
        print("SHELF_DATABASE_URL is required to run Shelf migrations.", file=sys.stderr)
        return 2

    try:
        import psycopg
    except ImportError:
        print(
            "Psycopg is not installed; install requirements-shelf-db.txt first.",
            file=sys.stderr,
        )
        return 2

    try:
        with psycopg.connect(dsn, connect_timeout=4) as connection:
            applied = apply_migrations(connection)
    except MigrationError as exc:
        print(f"Shelf migration failed: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:
        sqlstate = exc.sqlstate or "unknown"
        print(
            f"Shelf migration failed (SQLSTATE {sqlstate}); check database access and migration logs.",
            file=sys.stderr,
        )
        return 1

    if applied:
        print("Applied Shelf migrations: " + ", ".join(applied))
    else:
        print("Shelf database schema is up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
