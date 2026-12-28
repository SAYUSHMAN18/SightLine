"""Logical backup/restore rehearsal on an explicitly disposable Shelf test database."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import pytest


def fingerprint(connection):
    from psycopg import sql

    tables = connection.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname='shelf' ORDER BY tablename"
    ).fetchall()
    result = {}
    for (name,) in tables:
        # Order by the expression itself for deterministic bytewise sorting.
        query = sql.SQL(
            'SELECT to_jsonb(t)::text AS data FROM shelf.{} AS t ORDER BY to_jsonb(t)::text COLLATE "C"'
        )
        checksum = hashlib.sha256()
        count = 0
        for (row,) in connection.execute(query.format(sql.Identifier(name))):
            checksum.update(row.encode() + b"\n")
            count += 1
        result[name] = (count, checksum.digest())
    return result


@pytest.mark.skipif(
    not os.getenv("SHELF_RECOVERY_TEST"),
    reason="requires an explicitly disposable, idle Shelf test database",
)
def test_restore_shelf_database(tmp_path):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from scripts.check_shelf_database import check_database

    owner = conninfo_to_dict(os.environ["SHELF_DATABASE_ADMIN_DSN"])
    app = conninfo_to_dict(os.environ["SHELF_TEST_DSN"])
    target = "shelf_rehearsal_" + uuid4().hex
    env = dict(os.environ, PGPASSWORD=owner["password"], PGCONNECT_TIMEOUT="5")
    args = [
        "-h",
        owner["host"],
        "-p",
        owner.get("port", "5432"),
        "-U",
        owner["user"],
        "--no-password",
    ]
    archive = tmp_path / "synthetic-shelf.dump"
    binaries = Path(os.environ.get("SHELF_PG_BIN", ""))

    def command(name):
        container = os.getenv("SHELF_TEST_PG_CONTAINER")
        if container:
            return ["docker", "exec", "-i", "-e", "PGPASSWORD", container, name]
        return [shutil.which(name, path=str(binaries)) or shutil.which(name) or name]

    with psycopg.connect(**owner, autocommit=True) as admin:
        before = fingerprint(admin)
        assert before["participant_sessions"][0] and before["pack_assets"][0], (
            "Seed the test study first"
        )
        with archive.open("xb") as output:
            subprocess.run(
                [
                    *command("pg_dump"),
                    *args,
                    "--format=custom",
                    "--schema=shelf",
                    "-d",
                    owner["dbname"],
                ],
                stdout=output,
                env=env,
                check=True,
                timeout=120,
            )
        admin.execute(
            sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(
                sql.Identifier(target)
            )
        )
        try:
            with archive.open("rb") as source:
                subprocess.run(
                    [
                        *command("pg_restore"),
                        *args,
                        "--exit-on-error",
                        "--single-transaction",
                        "-d",
                        target,
                    ],
                    stdin=source,
                    env=env,
                    check=True,
                    timeout=120,
                )
            with psycopg.connect(**{**owner, "dbname": target}) as restored:
                assert fingerprint(restored) == before
            check_database(make_conninfo(**{**app, "dbname": target}))
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(target)))
            archive.unlink(missing_ok=True)
