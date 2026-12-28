"""Concurrent CPU API rehearsal using an isolated synthetic four-product study."""

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sightline.api.server import Settings, create_app
from test_shelf_catalog import headers, SECRET, WEBHOOK_SECRET, QUALITY_POLICY


@pytest.mark.skipif(
    not os.getenv("SHELF_TEST_DSN"), reason="requires disposable PostgreSQL"
)
def test_concurrent_four_product_study(tmp_path):
    app = create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            shelf_database_url=os.environ["SHELF_TEST_DSN"],
        )
    )
    with TestClient(app) as client:

        def post(path, body, auth):
            r = client.post(path, json=body, headers=auth)
            assert r.is_success, r.text
            return r.json()

        h = headers()
        org = post(
            "/v2/shelf/organizations",
            {"name": "Parallel study", "slug": "run-" + uuid4().hex},
            h,
        )["id"]
        root = "/v2/shelf/organizations/" + org
        study = post(
            root + "/studies",
            {"name": "Artwork comparison", "quality_policy": QUALITY_POLICY},
            h,
        )["id"]
        base = root + "/studies/" + study
        products = []
        for i in range(5):
            r = client.post(
                root + "/pack-assets?width=1&height=1",
                content=bytes([23, 55, i]),
                headers=h,
            )
            assert r.is_success
            artwork = r.json()
            if i < 4:
                p = post(
                    root + "/products",
                    {"name": f"Pack {i}", "brand": "Elm", **artwork},
                    h,
                )["id"]
                products.append(p)
                post(base + "/products", {"product_id": p, "position": i + 1}, h)
        assert client.patch(base, json={"status": "active"}, headers=h).is_success
        audience = "/v2/shelf/participate/" + org + "/" + study

        def participate(i):
            invite = post(
                base + "/invitations",
                {"target": products[0], "redesign": artwork["image_sha256"]},
                h,
            )
            auth = {"X-Invitation": invite["link"].rsplit("/", 1)[-1]}
            snapshot = post(audience + "/consent", {"adult_and_consents": True}, auth)
            assert len(snapshot["products"]) == 4
            answer = {
                "selected": products[i % 2],
                "elapsed_ms": 800 + i,
                "recall": "Elm",
            }
            post(audience + "/complete", answer, auth)
            post(
                audience + "/complete",
                {**answer, "idempotency_key": str(uuid4())},
                auth,
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(participate, range(16)))
        response = client.get(base + "/behavior-report", headers=h)
        assert response.is_success
        report = response.json()
        (comparison,) = report["comparisons"]
        assert comparison["completed_by_arm"] == {"original": 8, "redesign": 8}
        assert sum(r["correct_selections"] for r in report["revisions"]) == 8
