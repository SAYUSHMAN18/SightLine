import os
from uuid import uuid4
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sightline.api.server import Settings, create_app
from sightline.shelf.fieldwork import Answer, choose_balanced_arm
from sightline.shelf.analytics import (
    AreaOfInterest,
    _contains,
    generate_four_product_aois,
)
from sightline.shelf.packaging import pack_png
from test_shelf_catalog import headers, QUALITY_POLICY, SECRET, WEBHOOK_SECRET


def test_four_product_boundary_and_png():
    a = AreaOfInterest(
        aoi_id="4",
        product_id="4",
        layout_revision="1",
        x=0.5,
        y=0.5,
        width=0.5,
        height=0.5,
    )
    assert _contains(a, 1, 1) and _contains(a, 0.5, 0.5)
    assert not any(_contains(a, x, y) for x, y in [(0, 0), (0.4, 0.6), (0.6, 0.4)])
    assert pack_png(1, 1, bytes(3)).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        pack_png(10, 10, b"")


def test_four_product_layout_generates_non_overlapping_row_major_aois():
    aois = generate_four_product_aois(
        "layout-1",
        ["product-1", "product-2", "product-3", "product-4"],
    )

    assert [(aoi.x, aoi.y, aoi.width, aoi.height) for aoi in aois] == [
        (0.0, 0.0, 0.5, 0.5),
        (0.5, 0.0, 0.5, 0.5),
        (0.0, 0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5, 0.5),
    ]
    assert [aoi.product_id for aoi in aois] == [
        "product-1",
        "product-2",
        "product-3",
        "product-4",
    ]


def test_four_product_layout_rejects_missing_duplicate_or_extra_products():
    with pytest.raises(ValueError, match="exactly four"):
        generate_four_product_aois("layout-1", ["a", "b", "c"])
    with pytest.raises(ValueError, match="unique"):
        generate_four_product_aois("layout-1", ["a", "a", "b", "c"])


def test_fieldwork_answer_accepts_optional_idempotency_key():
    product_id = uuid4()
    answer = Answer(
        selected=product_id,
        elapsed_ms=1250,
        recall="Oak",
        idempotency_key=uuid4(),
    )
    assert answer.selected == product_id
    assert answer.elapsed_ms == 1250

    with pytest.raises(ValidationError):
        Answer(selected=product_id, elapsed_ms=-1, recall="Oak")


def test_experiment_assignment_always_uses_a_least_issued_arm(monkeypatch):
    monkeypatch.setattr(
        "sightline.shelf.fieldwork.secrets.choice",
        lambda candidates: candidates[0],
    )
    assert choose_balanced_arm({"original": 2, "redesign": 1}) == "redesign"
    assert choose_balanced_arm({}) == "original"


@pytest.mark.skipif(
    not os.getenv("SHELF_TEST_DSN"), reason="requires migrated disposable PostgreSQL"
)
def test_fieldwork_postgres(tmp_path):
    from scripts.check_shelf_database import check_database

    check_database(os.environ["SHELF_TEST_DSN"])
    app = create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            shelf_database_url=os.environ["SHELF_TEST_DSN"],
        )
    )
    with TestClient(app) as c:
        h = headers()

        def post(path, data, expected=201):
            r = c.post(path, json=data, headers=h)
            assert r.status_code == expected, r.text
            return r.json()

        org = post(
            "/v2/shelf/organizations", {"name": "Studio", "slug": "t-" + uuid4().hex}
        )["id"]
        root = "/v2/shelf/organizations/" + org
        study = post(
            root + "/studies", {"name": "Pilot", "quality_policy": QUALITY_POLICY}
        )["id"]
        base = root + "/studies/" + study
        ids = []
        for i in range(4):
            image = c.post(
                root + "/pack-assets?width=1&height=1",
                content=bytes([i, 0, 0]),
                headers=h,
            )
            assert image.status_code == 201, image.text
            product = post(
                root + "/products",
                {"name": f"Pack {i}", "brand": "Oak", **image.json()},
            )
            ids.append(product["id"])
            post(base + "/products", {"product_id": ids[-1], "position": i + 1})
        assert c.patch(base, json={"status": "active"}, headers=h).status_code == 200
        directory = c.get(
            "/v2/shelf/organizations", headers=headers(scopes=("shelf:read",))
        ).json()
        assert org in [o["id"] for o in directory["organizations"]]
        alternate = c.post(
            root + "/pack-assets?width=1&height=1", content=b"abc", headers=h
        ).json()["image_sha256"]
        assigned = []
        for _ in range(2):
            other = post(
                base + "/invitations", {"target": ids[0], "redesign": alternate}
            )["link"].split("/")[-1]
            design = c.post(
                "/v2/shelf/participate/" + org + "/" + study + "/consent",
                json={"adult_and_consents": True},
                headers={"X-Invitation": other},
            ).json()
            assigned.append(
                next(p["asset"] for p in design["products"] if p["id"] == ids[0])
            )
        assert len(set(assigned)) == 2 and alternate in assigned
        link = post(base + "/invitations", {"target": ids[0]})["link"]
        token = link.split("/")[-1]
        cap = {"X-Invitation": token}
        url = "/v2/shelf/participate/" + org + "/" + study
        body = {"adult_and_consents": True}
        assert (
            c.post(
                url + "/consent", json=body, headers={"X-Invitation": "wrong"}
            ).status_code
            == 403
        )
        assert (
            c.post(
                url + "/consent", json={"adult_and_consents": False}, headers=cap
            ).status_code
            == 422
        )
        snapshot = c.post(url + "/consent", json=body, headers=cap).json()
        assert c.post(url + "/consent", json=body, headers=cap).json() == snapshot
        assert sorted(p["id"] for p in snapshot["products"]) == sorted(ids)
        assert (
            c.get(
                url + "/artwork/" + snapshot["products"][0]["asset"], headers=cap
            ).headers["content-type"]
            == "image/png"
        )
        choice = {"selected": ids[0], "elapsed_ms": 1250, "recall": " oak "}
        for _ in range(2):
            assert (
                c.post(url + "/complete", json=choice, headers=cap).status_code == 200
            )
        assert (
            c.post(
                url + "/complete", json={**choice, "selected": ids[1]}, headers=cap
            ).status_code
            == 409
        )
        report = base + "/behavior-report"
        retry = {**choice, "idempotency_key": str(uuid4())}
        assert c.post(url + "/complete", json=retry, headers=cap).status_code == 200
        if os.getenv("SHELF_DATABASE_ADMIN_DSN"):
            import psycopg
            with psycopg.connect(os.environ["SHELF_DATABASE_ADMIN_DSN"]) as db:
                assert db.execute("SELECT count(*) FROM shelf.shopping_clicks WHERE study_id=%s", (study,)).fetchone()[0] == 1
        assert c.get(
            report, headers=headers("outsider", ("shelf:read",))
        ).status_code in (403, 404)
        (rev,) = c.get(report, headers=h).json()["revisions"]
        assert (
            rev["correct_selections"],
            rev["completed"],
            rev["exact_target_brand_recall"],
            rev["median_correct_search_ms"],
        ) == (1, 1, 1, 1250)
        assert c.delete(url, headers=cap).status_code == 200
        assert c.get(report, headers=h).json()["revisions"] == []
        assert c.post(url + "/consent", json=body, headers=cap).status_code == 403
