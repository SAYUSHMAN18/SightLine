"""Organization and customer-account persistence for Shelf."""
from __future__ import annotations

import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

AccountRole = Literal["owner", "admin", "researcher", "viewer"]

SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


@dataclass(frozen=True)
class Organization:
    id: str
    slug: str
    name: str
    role: str | None = None


@dataclass(frozen=True)
class OrganizationMember:
    organization_id: str
    identity_issuer: str
    identity_subject: str
    role: AccountRole
    display_name: str | None = None


class ShelfAccountStoreError(RuntimeError):
    pass


class SQLiteShelfAccountStore:
    """Development-only persistent account store; PostgreSQL remains the production target."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        try:
            self._connection = sqlite3.connect(
                self.path,
                timeout=2,
                isolation_level=None,
                check_same_thread=False,
            )
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA busy_timeout=2000")
            self._initialize()
        except sqlite3.Error as exc:
            if self._connection is not None:
                self._connection.close()
            self._connection = None
            raise ShelfAccountStoreError("Shelf account state unavailable") from exc

    def _initialize(self) -> None:
        assert self._connection is not None
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS shelf_organizations (
                id TEXT PRIMARY KEY,
                slug TEXT NOT NULL,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE UNIQUE INDEX IF NOT EXISTS shelf_organizations_slug_idx
                ON shelf_organizations(slug);
            CREATE TABLE IF NOT EXISTS shelf_accounts (
                identity_issuer TEXT NOT NULL,
                identity_subject TEXT NOT NULL,
                display_name TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (identity_issuer, identity_subject)
            );
            CREATE TABLE IF NOT EXISTS shelf_memberships (
                organization_id TEXT NOT NULL,
                identity_issuer TEXT NOT NULL,
                identity_subject TEXT NOT NULL,
                role TEXT NOT NULL CHECK (
                    role IN ('owner', 'admin', 'researcher', 'viewer')
                ),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (
                    organization_id,
                    identity_issuer,
                    identity_subject
                ),
                FOREIGN KEY (organization_id)
                    REFERENCES shelf_organizations(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS shelf_memberships_identity_idx
                ON shelf_memberships(identity_issuer, identity_subject);
            """
        )

    def ready(self) -> bool:
        with self._lock:
            return self._connection is not None

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _account(self, issuer: str, subject: str, display_name: str | None) -> None:
        assert self._connection is not None
        self._connection.execute(
            """
            INSERT INTO shelf_accounts (
                identity_issuer, identity_subject, display_name
            ) VALUES (?, ?, ?)
            ON CONFLICT(identity_issuer, identity_subject)
            DO UPDATE SET display_name = COALESCE(
                excluded.display_name, shelf_accounts.display_name
            )
            """,
            (issuer, subject, display_name),
        )

    def create_organization(
        self,
        slug: str,
        name: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> Organization:
        if SLUG_PATTERN.fullmatch(slug) is None:
            raise ShelfAccountStoreError("Organization slug is invalid")
        if not 1 <= len(name.strip()) <= 200:
            raise ShelfAccountStoreError("Organization name must contain 1 to 200 characters")
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            organization_id = str(uuid.uuid4())
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                self._account(identity_issuer, identity_subject, None)
                self._connection.execute(
                    "INSERT INTO shelf_organizations (id, slug, name) VALUES (?, ?, ?)",
                    (organization_id, slug, name.strip()),
                )
                self._connection.execute(
                    """
                    INSERT INTO shelf_memberships (
                        organization_id, identity_issuer, identity_subject, role
                    ) VALUES (?, ?, ?, 'owner')
                    """,
                    (organization_id, identity_issuer, identity_subject),
                )
                self._connection.commit()
            except sqlite3.IntegrityError as exc:
                self._connection.rollback()
                if "UNIQUE" in str(exc).upper() or "slug" in str(exc).lower():
                    raise ShelfAccountStoreError("Organization slug already exists") from exc
                raise ShelfAccountStoreError("Could not create organization") from exc
            except sqlite3.Error as exc:
                self._connection.rollback()
                raise ShelfAccountStoreError("Could not create organization") from exc
            return Organization(organization_id, slug, name.strip(), "owner")

    def list_organizations(
        self, identity_issuer: str, identity_subject: str
    ) -> list[Organization]:
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            try:
                rows = self._connection.execute(
                    """
                    SELECT o.id, o.slug, o.name, m.role
                    FROM shelf_organizations o
                    JOIN shelf_memberships m ON m.organization_id = o.id
                    WHERE m.identity_issuer = ? AND m.identity_subject = ?
                    ORDER BY o.created_at, o.id
                    """,
                    (identity_issuer, identity_subject),
                ).fetchall()
                return [Organization(*row) for row in rows]
            except sqlite3.Error as exc:
                raise ShelfAccountStoreError("Could not list organizations") from exc

    def get_organization(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> Organization | None:
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            row = self._connection.execute(
                """
                SELECT o.id, o.slug, o.name, m.role
                FROM shelf_organizations o
                JOIN shelf_memberships m ON m.organization_id = o.id
                WHERE o.id = ? AND m.identity_issuer = ? AND m.identity_subject = ?
                """,
                (organization_id, identity_issuer, identity_subject),
            ).fetchone()
            return Organization(*row) if row is not None else None

    def get_organization_by_id(self, organization_id: str) -> Organization | None:
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            row = self._connection.execute(
                "SELECT id, slug, name FROM shelf_organizations WHERE id = ?",
                (organization_id,),
            ).fetchone()
            return Organization(row[0], row[1], row[2]) if row is not None else None

    def list_all_organizations(self) -> list[Organization]:
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            rows = self._connection.execute(
                "SELECT id, slug, name FROM shelf_organizations "
                "ORDER BY created_at, id"
            ).fetchall()
            return [Organization(row[0], row[1], row[2]) for row in rows]

    def membership(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> AccountRole | None:
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            row = self._connection.execute(
                """
                SELECT role FROM shelf_memberships
                WHERE organization_id = ? AND identity_issuer = ? AND identity_subject = ?
                """,
                (organization_id, identity_issuer, identity_subject),
            ).fetchone()
            return row[0] if row is not None else None

    def add_member(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
        role: AccountRole,
        display_name: str | None = None,
    ) -> OrganizationMember:
        if role not in ("owner", "admin", "researcher", "viewer"):
            raise ShelfAccountStoreError("Invalid organization role")
        if not 1 <= len(identity_issuer) <= 512:
            raise ShelfAccountStoreError("Identity issuer is invalid")
        if not 1 <= len(identity_subject) <= 512:
            raise ShelfAccountStoreError("Identity subject is invalid")
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                self._account(identity_issuer, identity_subject, display_name)
                self._connection.execute(
                    """
                    INSERT INTO shelf_memberships (
                        organization_id, identity_issuer, identity_subject, role
                    ) VALUES (?, ?, ?, ?)
                    ON CONFLICT(
                        organization_id, identity_issuer, identity_subject
                    ) DO UPDATE SET role = excluded.role
                    """,
                    (organization_id, identity_issuer, identity_subject, role),
                )
                self._connection.commit()
            except sqlite3.Error as exc:
                self._connection.rollback()
                raise ShelfAccountStoreError("Could not add organization member") from exc
            return OrganizationMember(
                organization_id,
                identity_issuer,
                identity_subject,
                role,
                display_name,
            )

    def remove_member(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> bool:
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            try:
                role = self.membership(
                    organization_id, identity_issuer, identity_subject
                )
                if role == "owner":
                    owners = self._connection.execute(
                        """
                        SELECT COUNT(*) FROM shelf_memberships
                        WHERE organization_id = ? AND role = 'owner'
                        """,
                        (organization_id,),
                    ).fetchone()[0]
                    if owners <= 1:
                        raise ShelfAccountStoreError(
                            "An organization must retain at least one owner"
                        )
                cursor = self._connection.execute(
                    """
                    DELETE FROM shelf_memberships
                    WHERE organization_id = ? AND identity_issuer = ? AND identity_subject = ?
                    """,
                    (organization_id, identity_issuer, identity_subject),
                )
                return cursor.rowcount > 0
            except sqlite3.Error as exc:
                raise ShelfAccountStoreError("Could not remove organization member") from exc

    def list_members(self, organization_id: str) -> list[OrganizationMember]:
        with self._lock:
            if self._connection is None:
                raise ShelfAccountStoreError("Shelf account state unavailable")
            try:
                rows = self._connection.execute(
                    """
                    SELECT m.organization_id, m.identity_issuer, m.identity_subject,
                           m.role, a.display_name
                    FROM shelf_memberships m
                    LEFT JOIN shelf_accounts a
                      ON a.identity_issuer = m.identity_issuer
                     AND a.identity_subject = m.identity_subject
                    WHERE m.organization_id = ?
                    ORDER BY m.role, m.identity_issuer, m.identity_subject
                    """,
                    (organization_id,),
                ).fetchall()
                return [OrganizationMember(*row) for row in rows]
            except sqlite3.Error as exc:
                raise ShelfAccountStoreError("Could not list organization members") from exc


class PostgreSQLShelfAccountStore:
    """PostgreSQL-backed Shelf account store with transaction-scoped tenant context."""

    def __init__(self, dsn: str) -> None:
        if not dsn.strip():
            raise ShelfAccountStoreError("Shelf database URL is required")
        self.dsn = dsn

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise ShelfAccountStoreError(
                "Psycopg is unavailable; install requirements-shelf-db.txt"
            ) from exc
        try:
            return psycopg.connect(self.dsn, connect_timeout=4)
        except psycopg.Error as exc:
            raise ShelfAccountStoreError("Shelf account database unavailable") from exc

    def ready(self) -> bool:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    cursor.fetchone()
            return True
        except ShelfAccountStoreError:
            return False

    def close(self) -> None:
        return

    def create_organization(
        self,
        slug: str,
        name: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> Organization:
        if SLUG_PATTERN.fullmatch(slug) is None:
            raise ShelfAccountStoreError("Organization slug is invalid")
        if not 1 <= len(name.strip()) <= 200:
            raise ShelfAccountStoreError("Organization name must contain 1 to 200 characters")
        organization_id = str(uuid.uuid4())
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('shelf.organization_id', %s, true)", (organization_id,))
                    cursor.execute(
                        """
                        INSERT INTO shelf.customer_accounts (
                            identity_issuer, identity_subject
                        ) VALUES (%s, %s)
                        ON CONFLICT(identity_issuer, identity_subject) DO NOTHING
                        """,
                        (identity_issuer, identity_subject),
                    )
                    cursor.execute(
                        """
                        INSERT INTO shelf.organizations (id, slug, name)
                        VALUES (%s, %s, %s)
                        """,
                        (organization_id, slug, name.strip()),
                    )
                    cursor.execute(
                        """
                        INSERT INTO shelf.organization_members (
                            organization_id, identity_issuer, identity_subject, role
                        ) VALUES (%s, %s, %s, 'owner')
                        """,
                        (organization_id, identity_issuer, identity_subject),
                    )
        except Exception as exc:
            message = str(exc).lower()
            if "unique" in message or "duplicate" in message or "slug" in message:
                raise ShelfAccountStoreError("Organization slug already exists") from exc
            raise ShelfAccountStoreError("Could not create organization") from exc
        return Organization(organization_id, slug, name.strip(), "owner")

    def list_organizations(
        self, identity_issuer: str, identity_subject: str
    ) -> list[Organization]:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('shelf.issuer', %s, true), set_config('shelf.subject', %s, true)", (identity_issuer, identity_subject))
                    cursor.execute(
                        """
                        SELECT o.id::text, o.slug, o.name, m.role
                        FROM shelf.organizations o
                        JOIN shelf.organization_members m
                          ON m.organization_id = o.id
                        WHERE m.identity_issuer = %s
                          AND m.identity_subject = %s
                        ORDER BY o.created_at, o.id
                        """,
                        (identity_issuer, identity_subject),
                    )
                    return [Organization(str(row[0]), row[1], row[2], row[3]) for row in cursor.fetchall()]
        except Exception as exc:
            raise ShelfAccountStoreError("Could not list organizations") from exc

    def get_organization(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> Organization | None:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('shelf.organization_id', %s, true)",
                        (organization_id,),
                    )
                    cursor.execute(
                        """
                        SELECT o.id::text, o.slug, o.name, m.role
                        FROM shelf.organizations o
                        JOIN shelf.organization_members m
                          ON m.organization_id = o.id
                        WHERE o.id = %s
                          AND m.identity_issuer = %s
                          AND m.identity_subject = %s
                        """,
                        (organization_id, identity_issuer, identity_subject),
                    )
                    row = cursor.fetchone()
                    return Organization(str(row[0]), row[1], row[2], row[3]) if row else None
        except Exception as exc:
            raise ShelfAccountStoreError("Could not retrieve organization") from exc

    def get_organization_by_id(self, organization_id: str) -> Organization | None:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('shelf.organization_id', %s, true)", (organization_id,))
                    cursor.execute(
                        "SELECT id::text, slug, name FROM shelf.organizations WHERE id = %s",
                        (organization_id,),
                    )
                    row = cursor.fetchone()
                    return Organization(str(row[0]), row[1], row[2]) if row else None
        except Exception as exc:
            raise ShelfAccountStoreError("Could not retrieve organization") from exc

    def list_all_organizations(self) -> list[Organization]:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('shelf.directory_admin', 'on', true)")
                    cursor.execute(
                        "SELECT id::text, slug, name FROM shelf.organizations "
                        "ORDER BY created_at, id"
                    )
                    return [
                        Organization(str(row[0]), row[1], row[2])
                        for row in cursor.fetchall()
                    ]
        except Exception as exc:
            raise ShelfAccountStoreError("Could not list organizations") from exc

    def membership(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> AccountRole | None:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('shelf.organization_id', %s, true)",
                        (organization_id,),
                    )
                    cursor.execute(
                        """
                        SELECT role FROM shelf.organization_members
                        WHERE organization_id = %s
                          AND identity_issuer = %s
                          AND identity_subject = %s
                        """,
                        (organization_id, identity_issuer, identity_subject),
                    )
                    row = cursor.fetchone()
                    return row[0] if row else None
        except Exception as exc:
            raise ShelfAccountStoreError("Could not verify organization membership") from exc

    def add_member(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
        role: AccountRole,
        display_name: str | None = None,
    ) -> OrganizationMember:
        if role not in ("owner", "admin", "researcher", "viewer"):
            raise ShelfAccountStoreError("Invalid organization role")
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('shelf.organization_id', %s, true)",
                        (organization_id,),
                    )
                    cursor.execute(
                        """
                        INSERT INTO shelf.customer_accounts (
                            identity_issuer, identity_subject, display_name
                        ) VALUES (%s, %s, %s)
                        ON CONFLICT(identity_issuer, identity_subject)
                        DO UPDATE SET
                            display_name = COALESCE(
                                EXCLUDED.display_name,
                                shelf.customer_accounts.display_name
                            ),
                            updated_at = now()
                        """,
                        (identity_issuer, identity_subject, display_name),
                    )
                    cursor.execute(
                        """
                        INSERT INTO shelf.organization_members (
                            organization_id, identity_issuer, identity_subject, role
                        ) VALUES (%s, %s, %s, %s)
                        ON CONFLICT(
                            organization_id, identity_issuer, identity_subject
                        ) DO UPDATE SET role = EXCLUDED.role
                        """,
                        (organization_id, identity_issuer, identity_subject, role),
                    )
        except Exception as exc:
            raise ShelfAccountStoreError("Could not add organization member") from exc
        return OrganizationMember(
            organization_id,
            identity_issuer,
            identity_subject,
            role,
            display_name,
        )

    def remove_member(
        self,
        organization_id: str,
        identity_issuer: str,
        identity_subject: str,
    ) -> bool:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('shelf.organization_id', %s, true)",
                        (organization_id,),
                    )
                    cursor.execute(
                        "SELECT COUNT(*) FROM shelf.organization_members "
                        "WHERE organization_id = %s AND role = 'owner'",
                        (organization_id,),
                    )
                    owner_count = cursor.fetchone()[0]
                    cursor.execute(
                        "SELECT role FROM shelf.organization_members "
                        "WHERE organization_id = %s "
                        "AND identity_issuer = %s AND identity_subject = %s",
                        (organization_id, identity_issuer, identity_subject),
                    )
                    row = cursor.fetchone()
                    if row is not None and row[0] == "owner" and owner_count <= 1:
                        raise ShelfAccountStoreError(
                            "An organization must retain at least one owner"
                        )
                    cursor.execute(
                        """
                        DELETE FROM shelf.organization_members
                        WHERE organization_id = %s
                          AND identity_issuer = %s
                          AND identity_subject = %s
                        """,
                        (organization_id, identity_issuer, identity_subject),
                    )
                    return cursor.rowcount > 0
        except ShelfAccountStoreError:
            raise
        except Exception as exc:
            raise ShelfAccountStoreError("Could not remove organization member") from exc

    def list_members(self, organization_id: str) -> list[OrganizationMember]:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('shelf.organization_id', %s, true)",
                        (organization_id,),
                    )
                    cursor.execute(
                        """
                        SELECT m.organization_id::text, m.identity_issuer,
                               m.identity_subject, m.role, a.display_name
                        FROM shelf.organization_members m
                        LEFT JOIN shelf.customer_accounts a
                          ON a.identity_issuer = m.identity_issuer
                         AND a.identity_subject = m.identity_subject
                        WHERE m.organization_id = %s
                        ORDER BY m.role, m.identity_issuer, m.identity_subject
                        """,
                        (organization_id,),
                    )
                    return [
                        OrganizationMember(
                            str(row[0]),
                            row[1],
                            row[2],
                            row[3],
                            row[4],
                        )
                        for row in cursor.fetchall()
                    ]
        except Exception as exc:
            raise ShelfAccountStoreError("Could not list organization members") from exc


class LazySQLiteShelfAccountStore:
    """Create the development account database only when a Shelf operation uses it."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._store: SQLiteShelfAccountStore | None = None
        self._lock = threading.Lock()

    def _get(self) -> SQLiteShelfAccountStore:
        with self._lock:
            if self._store is None:
                self._store = SQLiteShelfAccountStore(self.path)
            return self._store

    def ready(self) -> bool:
        if self._store is None:
            return True
        return self._store.ready()

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None

    def create_organization(self, *args, **kwargs):
        return self._get().create_organization(*args, **kwargs)

    def list_organizations(self, *args, **kwargs):
        return self._get().list_organizations(*args, **kwargs)

    def list_all_organizations(self, *args, **kwargs):
        return self._get().list_all_organizations(*args, **kwargs)

    def get_organization(self, *args, **kwargs):
        return self._get().get_organization(*args, **kwargs)

    def get_organization_by_id(self, *args, **kwargs):
        return self._get().get_organization_by_id(*args, **kwargs)

    def membership(self, *args, **kwargs):
        return self._get().membership(*args, **kwargs)

    def add_member(self, *args, **kwargs):
        return self._get().add_member(*args, **kwargs)

    def remove_member(self, *args, **kwargs):
        return self._get().remove_member(*args, **kwargs)

    def list_members(self, *args, **kwargs):
        return self._get().list_members(*args, **kwargs)


class UnavailableShelfAccountStore:
    def ready(self) -> bool:
        return False

    def close(self) -> None:
        return

    def _unavailable(self, *_args, **_kwargs):
        raise ShelfAccountStoreError(
            "Shelf account storage is unavailable; configure SHELF_DATABASE_URL "
            "for production"
        )

    create_organization = _unavailable
    list_organizations = _unavailable
    get_organization = _unavailable
    membership = _unavailable
    add_member = _unavailable
    remove_member = _unavailable
    list_members = _unavailable
    get_organization_by_id = _unavailable
    list_all_organizations = _unavailable
