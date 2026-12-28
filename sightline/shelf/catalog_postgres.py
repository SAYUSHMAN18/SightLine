"""PostgreSQL-backed Shelf catalog operations."""
from __future__ import annotations

import json

from .catalog import (
    ShelfCatalogConflict,
    ShelfCatalogError,
    ShelfCatalogNotFound,
    Study,
    Product,
    StudyProduct,
)


class PostgreSQLShelfCatalogStore:
    def __init__(self, dsn: str) -> None:
        if not dsn.strip():
            raise ShelfCatalogError("Shelf database URL is required")
        self.dsn = dsn

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise ShelfCatalogError(
                "Psycopg is unavailable; install requirements-shelf-db.txt"
            ) from exc
        try:
            return psycopg.connect(self.dsn, connect_timeout=4)
        except psycopg.Error as exc:
            raise ShelfCatalogError("Shelf catalog database unavailable") from exc

    def ready(self) -> bool:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    cursor.fetchone()
            return True
        except ShelfCatalogError:
            return False

    def close(self) -> None:
        return

    def _context(self, cursor, organization_id: str) -> None:
        cursor.execute(
            "SELECT set_config('shelf.organization_id', %s, true)",
            (organization_id,),
        )

    def create_study(self, organization_id: str, name: str, quality_policy: dict) -> Study:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        INSERT INTO shelf.studies (
                            organization_id, name, status, quality_policy
                        ) VALUES (%s, %s, 'draft', %s)
                        RETURNING id::text, organization_id::text, name, status, quality_policy
                        """,
                        (organization_id, name.strip(), __import__("json").dumps(quality_policy)),
                    )
                    row = cursor.fetchone()
                    return Study(str(row[0]), str(row[1]), row[2], row[3], row[4])
        except Exception as exc:
            raise ShelfCatalogError("Could not create study") from exc

    def list_studies(self, organization_id: str) -> list[Study]:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        SELECT id::text, organization_id::text, name, status, quality_policy
                        FROM shelf.studies
                        WHERE organization_id = %s
                        ORDER BY created_at, id
                        """,
                        (organization_id,),
                    )
                    return [Study(str(row[0]), str(row[1]), row[2], row[3], row[4]) for row in cursor.fetchall()]
        except Exception as exc:
            raise ShelfCatalogError("Could not list studies") from exc

    def get_study(self, organization_id: str, study_id: str) -> Study | None:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        SELECT id::text, organization_id::text, name, status, quality_policy
                        FROM shelf.studies
                        WHERE organization_id = %s AND id = %s
                        """,
                        (organization_id, study_id),
                    )
                    row = cursor.fetchone()
                    return Study(str(row[0]), str(row[1]), row[2], row[3], row[4]) if row else None
        except Exception as exc:
            raise ShelfCatalogError("Could not retrieve study") from exc

    def update_study(
        self,
        organization_id: str,
        study_id: str,
        *,
        name: str | None = None,
        status: str | None = None,
        quality_policy: dict | None = None,
    ) -> Study:
        study = self.get_study(organization_id, study_id)
        if study is None:
            raise ShelfCatalogNotFound("Study not found")
        allowed = {
            "draft": {"active", "archived"},
            "active": {"paused", "completed", "archived"},
            "paused": {"active", "completed", "archived"},
            "completed": {"archived"},
            "archived": set(),
        }
        if status is not None:
            if status == study.status:
                raise ShelfCatalogConflict(f"Study is already in {status} status")
            if status not in allowed[study.status]:
                raise ShelfCatalogConflict(
                    f"Cannot transition study from {study.status} to {status}"
                )
        if study.status != "draft" and quality_policy is not None:
            raise ShelfCatalogConflict("Quality policy cannot change after study activation")
        new_name = name.strip() if name is not None else study.name
        new_status = status if status is not None else study.status
        new_policy = quality_policy if quality_policy is not None else study.quality_policy
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        UPDATE shelf.studies
                        SET name = %s, status = %s, quality_policy = %s, updated_at = now()
                        WHERE organization_id = %s AND id = %s
                        RETURNING id::text, organization_id::text, name, status, quality_policy
                        """,
                        (
                            new_name,
                            new_status,
                            __import__("json").dumps(new_policy),
                            organization_id,
                            study_id,
                        ),
                    )
                    row = cursor.fetchone()
                    return Study(str(row[0]), str(row[1]), row[2], row[3], row[4])
        except ShelfCatalogError:
            raise
        except Exception as exc:
            raise ShelfCatalogError("Could not update study") from exc

    def create_product(
        self,
        organization_id: str,
        name: str,
        brand: str | None,
        metadata: dict,
        image_object_key: str | None,
        image_sha256: str | None,
    ) -> Product:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        INSERT INTO shelf.products (
                            organization_id, name, brand, metadata,
                            image_object_key, image_sha256
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        RETURNING id::text, organization_id::text, name, brand,
                                  metadata, image_object_key, image_sha256
                        """,
                        (
                            organization_id,
                            name.strip(),
                            brand,
                            json.dumps(metadata),
                            image_object_key,
                            bytes.fromhex(image_sha256) if image_sha256 else None,
                        ),
                    )
                    row = cursor.fetchone()
                    return Product(
                        str(row[0]),
                        str(row[1]),
                        row[2],
                        row[3],
                        row[4],
                        row[5],
                        row[6].hex() if row[6] is not None else None,
                    )
        except Exception as exc:
            raise ShelfCatalogError("Could not create product") from exc

    def list_products(self, organization_id: str) -> list[Product]:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        SELECT id::text, organization_id::text, name, brand, metadata,
                               image_object_key, image_sha256
                        FROM shelf.products
                        WHERE organization_id = %s
                        ORDER BY name, id
                        """,
                        (organization_id,),
                    )
                    return [
                        Product(
                            str(row[0]),
                            str(row[1]),
                            row[2],
                            row[3],
                            row[4],
                            row[5],
                            row[6].hex() if row[6] is not None else None,
                        )
                        for row in cursor.fetchall()
                    ]
        except Exception as exc:
            raise ShelfCatalogError("Could not list products") from exc

    def get_product(self, organization_id: str, product_id: str) -> Product | None:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        SELECT id::text, organization_id::text, name, brand, metadata,
                               image_object_key, image_sha256
                        FROM shelf.products
                        WHERE organization_id = %s AND id = %s
                        """,
                        (organization_id, product_id),
                    )
                    row = cursor.fetchone()
                    return (
                        Product(
                            str(row[0]),
                            str(row[1]),
                            row[2],
                            row[3],
                            row[4],
                            row[5],
                            row[6].hex() if row[6] is not None else None,
                        )
                        if row
                        else None
                    )
        except Exception as exc:
            raise ShelfCatalogError("Could not retrieve product") from exc

    def associate_product(
        self,
        organization_id: str,
        study_id: str,
        product_id: str,
        position: int,
    ) -> StudyProduct:
        if self.get_study(organization_id, study_id) is None:
            raise ShelfCatalogNotFound("Study not found")
        product = self.get_product(organization_id, product_id)
        if product is None:
            raise ShelfCatalogNotFound("Product not found")
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        INSERT INTO shelf.study_products (
                            organization_id, study_id, product_id, position
                        ) VALUES (%s, %s, %s, %s)
                        RETURNING study_id::text, product_id::text, position
                        """,
                        (organization_id, study_id, product_id, position),
                    )
                    row = cursor.fetchone()
                    return StudyProduct(
                        str(row[0]),
                        str(row[1]),
                        row[2],
                        product.name,
                        product.brand,
                    )
        except ShelfCatalogError:
            raise
        except Exception as exc:
            message = str(exc).lower()
            if "unique" in message or "duplicate" in message:
                raise ShelfCatalogConflict(
                    "Product or position is already assigned to this study"
                ) from exc
            raise ShelfCatalogError("Could not associate product") from exc

    def list_study_products(
        self,
        organization_id: str,
        study_id: str,
    ) -> list[StudyProduct]:
        if self.get_study(organization_id, study_id) is None:
            raise ShelfCatalogNotFound("Study not found")
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        SELECT sp.study_id::text, sp.product_id::text, sp.position,
                               p.name, p.brand
                        FROM shelf.study_products sp
                        JOIN shelf.products p
                          ON p.id = sp.product_id
                         AND p.organization_id = sp.organization_id
                        WHERE sp.organization_id = %s AND sp.study_id = %s
                        ORDER BY sp.position
                        """,
                        (organization_id, study_id),
                    )
                    return [StudyProduct(*row) for row in cursor.fetchall()]
        except Exception as exc:
            raise ShelfCatalogError("Could not list study products") from exc

    def disassociate_product(
        self,
        organization_id: str,
        study_id: str,
        product_id: str,
    ) -> bool:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    self._context(cursor, organization_id)
                    cursor.execute(
                        """
                        DELETE FROM shelf.study_products
                        WHERE organization_id = %s AND study_id = %s AND product_id = %s
                        """,
                        (organization_id, study_id, product_id),
                    )
                    return cursor.rowcount > 0
        except Exception as exc:
            raise ShelfCatalogError("Could not disassociate product") from exc
