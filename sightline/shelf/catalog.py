"""Tenant-scoped Shelf study and product catalog."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


StudyStatus = Literal["draft", "active", "paused", "completed", "archived"]


@dataclass(frozen=True)
class Study:
    id: str
    organization_id: str
    name: str
    status: StudyStatus
    quality_policy: dict


@dataclass(frozen=True)
class Product:
    id: str
    organization_id: str
    name: str
    brand: str | None
    metadata: dict
    image_object_key: str | None
    image_sha256: str | None


@dataclass(frozen=True)
class StudyProduct:
    study_id: str
    product_id: str
    position: int
    name: str
    brand: str | None


class ShelfCatalogError(RuntimeError):
    pass


class ShelfCatalogNotFound(ShelfCatalogError):
    pass


class ShelfCatalogConflict(ShelfCatalogError):
    pass


ALLOWED_TRANSITIONS: dict[StudyStatus, set[StudyStatus]] = {
    "draft": {"active", "archived"},
    "active": {"paused", "completed", "archived"},
    "paused": {"active", "completed", "archived"},
    "completed": {"archived"},
    "archived": set(),
}


class SQLiteShelfCatalogStore:
    """Development/pilot catalog persistence; PostgreSQL remains the production target."""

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
            raise ShelfCatalogError("Shelf catalog state unavailable") from exc

    def _initialize(self) -> None:
        assert self._connection is not None
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS shelf_studies (
                id TEXT PRIMARY KEY,
                organization_id TEXT NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('draft', 'active', 'paused', 'completed', 'archived')
                ),
                quality_policy TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (organization_id, id)
            );
            CREATE INDEX IF NOT EXISTS shelf_studies_org_idx
                ON shelf_studies(organization_id, status, created_at);

            CREATE TABLE IF NOT EXISTS shelf_products (
                id TEXT PRIMARY KEY,
                organization_id TEXT NOT NULL,
                name TEXT NOT NULL,
                brand TEXT,
                metadata TEXT NOT NULL,
                image_object_key TEXT,
                image_sha256 TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (organization_id, id)
            );
            CREATE INDEX IF NOT EXISTS shelf_products_org_idx
                ON shelf_products(organization_id, name);

            CREATE TABLE IF NOT EXISTS shelf_study_products (
                organization_id TEXT NOT NULL,
                study_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                position INTEGER NOT NULL CHECK (position BETWEEN 1 AND 4),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (organization_id, study_id, product_id),
                UNIQUE (organization_id, study_id, position),
                FOREIGN KEY (study_id) REFERENCES shelf_studies(id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES shelf_products(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS shelf_study_products_product_idx
                ON shelf_study_products(organization_id, product_id);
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

    def create_study(
        self,
        organization_id: str,
        name: str,
        quality_policy: dict,
    ) -> Study:
        study_id = str(uuid.uuid4())
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            try:
                self._connection.execute(
                    """
                    INSERT INTO shelf_studies (
                        id, organization_id, name, status, quality_policy
                    ) VALUES (?, ?, ?, 'draft', ?)
                    """,
                    (
                        study_id,
                        organization_id,
                        name.strip(),
                        json.dumps(quality_policy, separators=(",", ":")),
                    ),
                )
            except sqlite3.Error as exc:
                raise ShelfCatalogError("Could not create study") from exc
            return Study(study_id, organization_id, name.strip(), "draft", quality_policy)

    def list_studies(self, organization_id: str) -> list[Study]:
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            rows = self._connection.execute(
                """
                SELECT id, organization_id, name, status, quality_policy
                FROM shelf_studies
                WHERE organization_id = ?
                ORDER BY created_at, id
                """,
                (organization_id,),
            ).fetchall()
            return [
                Study(row[0], row[1], row[2], row[3], json.loads(row[4]))
                for row in rows
            ]

    def get_study(self, organization_id: str, study_id: str) -> Study | None:
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            row = self._connection.execute(
                """
                SELECT id, organization_id, name, status, quality_policy
                FROM shelf_studies
                WHERE organization_id = ? AND id = ?
                """,
                (organization_id, study_id),
            ).fetchone()
            return (
                Study(row[0], row[1], row[2], row[3], json.loads(row[4]))
                if row is not None
                else None
            )

    def update_study(
        self,
        organization_id: str,
        study_id: str,
        *,
        name: str | None = None,
        status: StudyStatus | None = None,
        quality_policy: dict | None = None,
    ) -> Study:
        study = self.get_study(organization_id, study_id)
        if study is None:
            raise ShelfCatalogNotFound("Study not found")
        if status is not None:
            if status == study.status:
                raise ShelfCatalogConflict(
                    f"Study is already in {status} status"
                )
            if status not in ALLOWED_TRANSITIONS[study.status]:
                raise ShelfCatalogConflict(
                    f"Cannot transition study from {study.status} to {status}"
                )
        if study.status != "draft" and quality_policy is not None:
            raise ShelfCatalogConflict("Quality policy cannot change after study activation")

        new_name = name.strip() if name is not None else study.name
        new_status = status if status is not None else study.status
        new_policy = quality_policy if quality_policy is not None else study.quality_policy
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            try:
                self._connection.execute(
                    """
                    UPDATE shelf_studies
                    SET name = ?, status = ?, quality_policy = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE organization_id = ? AND id = ?
                    """,
                    (
                        new_name,
                        new_status,
                        json.dumps(new_policy, separators=(",", ":")),
                        organization_id,
                        study_id,
                    ),
                )
            except sqlite3.Error as exc:
                raise ShelfCatalogError("Could not update study") from exc
        return Study(study_id, organization_id, new_name, new_status, new_policy)

    def create_product(
        self,
        organization_id: str,
        name: str,
        brand: str | None,
        metadata: dict,
        image_object_key: str | None,
        image_sha256: str | None,
    ) -> Product:
        product_id = str(uuid.uuid4())
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            try:
                self._connection.execute(
                    """
                    INSERT INTO shelf_products (
                        id, organization_id, name, brand, metadata,
                        image_object_key, image_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        product_id,
                        organization_id,
                        name.strip(),
                        brand,
                        json.dumps(metadata, separators=(",", ":")),
                        image_object_key,
                        image_sha256,
                    ),
                )
            except sqlite3.Error as exc:
                raise ShelfCatalogError("Could not create product") from exc
        return Product(
            product_id,
            organization_id,
            name.strip(),
            brand,
            metadata,
            image_object_key,
            image_sha256,
        )

    def list_products(self, organization_id: str) -> list[Product]:
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            rows = self._connection.execute(
                """
                SELECT id, organization_id, name, brand, metadata,
                       image_object_key, image_sha256
                FROM shelf_products
                WHERE organization_id = ?
                ORDER BY name, id
                """,
                (organization_id,),
            ).fetchall()
            return [
                Product(
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    json.loads(row[4]),
                    row[5],
                    row[6],
                )
                for row in rows
            ]

    def get_product(self, organization_id: str, product_id: str) -> Product | None:
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            row = self._connection.execute(
                """
                SELECT id, organization_id, name, brand, metadata,
                       image_object_key, image_sha256
                FROM shelf_products
                WHERE organization_id = ? AND id = ?
                """,
                (organization_id, product_id),
            ).fetchone()
            return (
                Product(
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    json.loads(row[4]),
                    row[5],
                    row[6],
                )
                if row is not None
                else None
            )

    def associate_product(
        self,
        organization_id: str,
        study_id: str,
        product_id: str,
        position: int,
    ) -> StudyProduct:
        study = self.get_study(organization_id, study_id)
        product = self.get_product(organization_id, product_id)
        if study is None or product is None:
            raise ShelfCatalogNotFound("Study or product not found")
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            try:
                self._connection.execute(
                    """
                    INSERT INTO shelf_study_products (
                        organization_id, study_id, product_id, position
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (organization_id, study_id, product_id, position),
                )
            except sqlite3.IntegrityError as exc:
                raise ShelfCatalogConflict(
                    "Product or position is already assigned to this study"
                ) from exc
            except sqlite3.Error as exc:
                raise ShelfCatalogError("Could not associate product") from exc
        return StudyProduct(study_id, product_id, position, product.name, product.brand)

    def list_study_products(
        self,
        organization_id: str,
        study_id: str,
    ) -> list[StudyProduct]:
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            rows = self._connection.execute(
                """
                SELECT sp.study_id, sp.product_id, sp.position, p.name, p.brand
                FROM shelf_study_products sp
                JOIN shelf_products p
                  ON p.id = sp.product_id
                 AND p.organization_id = sp.organization_id
                WHERE sp.organization_id = ? AND sp.study_id = ?
                ORDER BY sp.position
                """,
                (organization_id, study_id),
            ).fetchall()
            return [StudyProduct(*row) for row in rows]

    def disassociate_product(
        self,
        organization_id: str,
        study_id: str,
        product_id: str,
    ) -> bool:
        with self._lock:
            if self._connection is None:
                raise ShelfCatalogError("Shelf catalog state unavailable")
            cursor = self._connection.execute(
                """
                DELETE FROM shelf_study_products
                WHERE organization_id = ? AND study_id = ? AND product_id = ?
                """,
                (organization_id, study_id, product_id),
            )
            return cursor.rowcount > 0


class LazySQLiteShelfCatalogStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._store: SQLiteShelfCatalogStore | None = None
        self._lock = threading.Lock()

    def _get(self) -> SQLiteShelfCatalogStore:
        with self._lock:
            if self._store is None:
                self._store = SQLiteShelfCatalogStore(self.path)
            return self._store

    def ready(self) -> bool:
        return self._store.ready() if self._store is not None else True

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None

    def create_study(self, *args, **kwargs):
        return self._get().create_study(*args, **kwargs)

    def list_studies(self, *args, **kwargs):
        return self._get().list_studies(*args, **kwargs)

    def get_study(self, *args, **kwargs):
        return self._get().get_study(*args, **kwargs)

    def update_study(self, *args, **kwargs):
        return self._get().update_study(*args, **kwargs)

    def create_product(self, *args, **kwargs):
        return self._get().create_product(*args, **kwargs)

    def list_products(self, *args, **kwargs):
        return self._get().list_products(*args, **kwargs)

    def get_product(self, *args, **kwargs):
        return self._get().get_product(*args, **kwargs)

    def associate_product(self, *args, **kwargs):
        return self._get().associate_product(*args, **kwargs)

    def list_study_products(self, *args, **kwargs):
        return self._get().list_study_products(*args, **kwargs)

    def disassociate_product(self, *args, **kwargs):
        return self._get().disassociate_product(*args, **kwargs)


class UnavailableShelfCatalogStore:
    def ready(self) -> bool:
        return False

    def close(self) -> None:
        return

    def _unavailable(self, *_args, **_kwargs):
        raise ShelfCatalogError(
            "Shelf catalog storage is unavailable; configure SHELF_DATABASE_URL "
            "for production"
        )

    create_study = _unavailable
    list_studies = _unavailable
    get_study = _unavailable
    update_study = _unavailable
    create_product = _unavailable
    list_products = _unavailable
    get_product = _unavailable
    associate_product = _unavailable
    list_study_products = _unavailable
    disassociate_product = _unavailable
