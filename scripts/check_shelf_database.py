"""Check the Shelf application role, migrations, and tenant RLS without modifying state."""

import argparse
import hashlib
import os
import sys

from scripts.migrate_shelf import MigrationError, discover_migrations, MIGRATIONS_DIR

TENANT_TABLES = (
    "organizations",
    "organization_members",
    "studies",
    "products",
    "pack_assets",
    "study_products",
    "participants",
    "participant_invitations",
    "consent_records",
    "participant_sessions",
    "product_aois",
    "gaze_events",
    "shopping_clicks",
)
EXTRA_TENANT_POLICIES = {
    "organizations": (
        "organization_directory_read",
        "SELECT",
        "current_setting('shelf.directory_admin', true) = 'on' OR EXISTS "
        "(SELECT 1 FROM shelf.organization_members m "
        "WHERE m.organization_id = organizations.id "
        "AND m.identity_issuer = NULLIF(current_setting('shelf.issuer', true), '') "
        "AND m.identity_subject = NULLIF(current_setting('shelf.subject', true), ''))",
    ),
    "organization_members": (
        "member_directory_read",
        "SELECT",
        "identity_issuer = NULLIF(current_setting('shelf.issuer', true), '') AND "
        "identity_subject = NULLIF(current_setting('shelf.subject', true), '')",
    ),
}


def _normalize_policy_expression(expression):
    if expression is None:
        return None
    return "".join(
        character.lower()
        for character in expression.replace("::text", "")
        if not character.isspace() and character not in "()"
    )


def check_database(dsn):
    import psycopg

    with psycopg.connect(dsn, connect_timeout=4) as conn:
        role = conn.execute(
            """
            SELECT r.rolsuper OR r.rolbypassrls OR EXISTS (
                SELECT 1
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'shelf'
                  AND c.relkind = 'r'
                  AND c.relname = ANY(%s)
                  AND pg_has_role(current_user, c.relowner, 'USAGE')
            )
            FROM pg_roles r
            WHERE r.rolname = current_user
            """,
            (list(TENANT_TABLES),),
        ).fetchone()
        if role is None:
            raise ValueError("Could not verify the Shelf application role")
        unsafe = role[0]
        if unsafe:
            raise ValueError(
                "Use a separate non-owner Shelf application role without RLS bypass"
            )

        rls_tables = conn.execute(
            """
            SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'shelf'
              AND c.relkind = 'r'
              AND c.relname = ANY(%s)
            """,
            (list(TENANT_TABLES),),
        ).fetchall()
        enabled = {
            name
            for name, rls_enabled, rls_forced in rls_tables
            if rls_enabled and rls_forced
        }
        if enabled != set(TENANT_TABLES):
            raise ValueError(
                "Tenant row-level security must be enabled and forced on every Shelf data table"
            )

        policies = conn.execute(
            """
            SELECT tablename, policyname, permissive, roles, cmd, qual, with_check
            FROM pg_policies
            WHERE schemaname = 'shelf'
              AND tablename = ANY(%s)
            """,
            (list(TENANT_TABLES),),
        ).fetchall()
        policies_by_table = {}
        for policy in policies:
            policies_by_table.setdefault(policy[0], []).append(policy)
        for table in TENANT_TABLES:
            table_policies = policies_by_table.get(table, [])
            expected_names = {"organization_scope"}
            if table in EXTRA_TENANT_POLICIES:
                expected_names.add(EXTRA_TENANT_POLICIES[table][0])
            if {policy[1] for policy in table_policies} != expected_names:
                raise ValueError(
                    "Tenant organization policies are missing or altered"
                )
            for _, name, permissive, roles, command, using, check in table_policies:
                if name == "organization_scope":
                    expected_column = (
                        "id" if table == "organizations" else "organization_id"
                    )
                    expected_command = "ALL"
                    expected_expression = _normalize_policy_expression(
                        f"{expected_column} = shelf.current_organization_id()"
                    )
                    expected_check = expected_expression
                else:
                    _, expected_command, extra_expression = EXTRA_TENANT_POLICIES[
                        table
                    ]
                    expected_expression = _normalize_policy_expression(
                        extra_expression
                    )
                    expected_check = None
                if (
                    permissive.upper() != "PERMISSIVE"
                    or set(roles) != {"public"}
                    or command.upper() != expected_command
                    or _normalize_policy_expression(using) != expected_expression
                    or _normalize_policy_expression(check) != expected_check
                ):
                    raise ValueError(
                        "Tenant organization policies are missing or altered"
                    )

        records = dict(
            conn.execute(
                "SELECT version,checksum FROM shelf.schema_migrations"
            ).fetchall()
        )
        expected = {
            v: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for v, p in discover_migrations(MIGRATIONS_DIR)
        }
        if records != expected:
            raise ValueError(
                "Apply the matching Shelf migrations with the migration role"
            )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the Shelf application database role, migrations, and tenant RLS."
        )
    )
    parser.parse_args(argv)
    dsn = os.environ.get("SHELF_DATABASE_URL", "").strip()
    if not dsn:
        parser.error("SHELF_DATABASE_URL must contain the application-role URL")

    try:
        import psycopg
    except ImportError:
        parser.error("Psycopg is unavailable; install requirements-shelf-db.txt")

    try:
        check_database(dsn)
    except (MigrationError, ValueError) as exc:
        print(f"Shelf database check failed: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:
        sqlstate = exc.sqlstate or "unknown"
        print(
            f"Shelf database check failed (SQLSTATE {sqlstate}); "
            "check database access and migration logs.",
            file=sys.stderr,
        )
        return 1

    print(
        "Shelf application role, migration checksums, and tenant RLS are valid."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
