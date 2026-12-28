"""Apply Creative QA migrations after the shared Shelf identity schema."""

import os
from pathlib import Path
import sys

from dotenv import load_dotenv
import psycopg
from psycopg import sql

from scripts.migrate_shelf import apply_migrations, MigrationError

MIGRATIONS = (
    Path(__file__).resolve().parents[1] / "sightline" / "creative_qa" / "migrations"
)


def migrate(db):
    return apply_migrations(db, MIGRATIONS, schema="creative")


def grants(db):
    """Use after provisioning the two LOGIN roles with separate credentials."""
    statements = (
        "GRANT USAGE ON SCHEMA creative,shelf TO creative_qa_app,creative_qa_worker",
        "GRANT SELECT ON creative.schema_migrations TO creative_qa_app,creative_qa_worker",
        "GRANT SELECT,INSERT ON shelf.organizations,shelf.organization_members,shelf.customer_accounts TO creative_qa_app",
        "GRANT SELECT,INSERT,UPDATE,DELETE ON creative.campaigns TO creative_qa_app",
        "GRANT SELECT,INSERT,DELETE ON creative.briefs,creative.exports TO creative_qa_app",
        "GRANT SELECT,INSERT,DELETE ON creative.product_references TO creative_qa_app",
        "GRANT SELECT,INSERT,DELETE ON creative.jobs TO creative_qa_app",
        "GRANT SELECT,INSERT,DELETE ON creative.review_decisions TO creative_qa_app",
        "GRANT SELECT,INSERT ON creative.audit_events TO creative_qa_app",
        "GRANT SELECT ON creative.briefs,creative.exports TO creative_qa_worker",
        "GRANT SELECT ON creative.product_references TO creative_qa_worker",
        "GRANT SELECT,UPDATE ON creative.jobs TO creative_qa_worker",
    )
    for statement in statements:
        db.execute(statement)


def provision_local(db, api_password, worker_password):
    migrate(db)
    for role, password in (
        ("creative_qa_app", api_password),
        ("creative_qa_worker", worker_password),
    ):
        identifier = sql.Identifier(role)
        if not db.execute(
            "SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)
        ).fetchone():
            db.execute(sql.SQL("CREATE ROLE {} LOGIN").format(identifier))
        db.execute(
            sql.SQL("ALTER ROLE {} PASSWORD {}").format(
                identifier, sql.Literal(password)
            )
        )
    grants(db)


def main():
    load_dotenv()
    dsn = os.getenv("CREATIVE_MIGRATION_DSN")
    if not dsn:
        print(
            "Set CREATIVE_MIGRATION_DSN to the migration connection.", file=sys.stderr
        )
        return 2
    try:
        with psycopg.connect(dsn, connect_timeout=5) as db:
            print("Applied Creative QA migrations:", ", ".join(migrate(db)) or "none")
    except (psycopg.Error, MigrationError):
        print(
            "Creative QA migration failed. Verify the database and base Shelf migrations.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
