import hashlib

from fastapi.testclient import TestClient

from sightline.api.auth import issue
from sightline.api.server import Settings, create_app


SECRET = "test-shelf-catalog-" + "x" * 32
WEBHOOK_SECRET = "w" * 32


def headers(subject="owner", scopes=("admin",), issuer="test.example"):
    token = issue(
        SECRET,
        subject,
        list(scopes),
        identity_issuer=issuer,
    )
    return {"Authorization": f"Bearer {token}"}


def make_app(tmp_path):
    return create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            shelf_account_state_path=str(tmp_path / "accounts.sqlite3"),
            shelf_catalog_state_path=str(tmp_path / "catalog.sqlite3"),
            environment="development",
        )
    )


QUALITY_POLICY = {
    "policy_version": "shelf-policy-1",
    "minimum_confidence": 0.7,
    "maximum_uncertainty_x": 0.1,
    "maximum_uncertainty_y": 0.1,
    "maximum_gap_ms": 200,
    "minimum_visit_ms": 100,
}


def create_organization(client, subject="owner"):
    response = client.post(
        "/v2/shelf/organizations",
        json={"slug": "research-lab", "name": "Research Lab"},
        headers=headers(subject, ("admin",), "test.example"),
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_study_and_product_crud_is_tenant_scoped(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        organization_id = create_organization(client)
        study = client.post(
            f"/v2/shelf/organizations/{organization_id}/studies",
            json={"name": "Shelf Test", "quality_policy": QUALITY_POLICY},
            headers=headers(scopes=("shelf:write",)),
        )
        assert study.status_code == 201
        study_id = study.json()["id"]

        product = client.post(
            f"/v2/shelf/organizations/{organization_id}/products",
            json={
                "name": "Coffee Box",
                "brand": "North",
                "metadata": {"sku": "coffee-1"},
            },
            headers=headers(scopes=("shelf:write",)),
        )
        assert product.status_code == 201
        product_id = product.json()["id"]

        associated = client.post(
            f"/v2/shelf/organizations/{organization_id}/studies/{study_id}/products",
            json={"product_id": product_id, "position": 1},
            headers=headers(scopes=("shelf:write",)),
        )
        assert associated.status_code == 201

        listed = client.get(
            f"/v2/shelf/organizations/{organization_id}/studies",
            headers=headers(scopes=("shelf:read",)),
        )
        assert listed.status_code == 200
        assert listed.json()["studies"][0]["id"] == study_id

        detail = client.get(
            f"/v2/shelf/organizations/{organization_id}/studies/{study_id}",
            headers=headers(scopes=("shelf:read",)),
        )
        assert detail.status_code == 200
        assert detail.json()["products"][0]["product_id"] == product_id

        updated = client.patch(
            f"/v2/shelf/organizations/{organization_id}/studies/{study_id}",
            json={"status": "active"},
            headers=headers(scopes=("shelf:write",)),
        )
        assert updated.status_code == 200
        assert updated.json()["status"] == "active"

        disassociated = client.delete(
            f"/v2/shelf/organizations/{organization_id}/studies/{study_id}/products/{product_id}",
            headers=headers(scopes=("shelf:write",)),
        )
        assert disassociated.status_code == 200


def test_catalog_rejects_cross_tenant_ids_and_invalid_status_transition(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        first_id = create_organization(client, "owner")
        second_org = client.post(
            "/v2/shelf/organizations",
            json={"slug": "second-lab", "name": "Second Lab"},
            headers=headers("owner2", ("admin",), "test.example"),
        )
        second_id = second_org.json()["id"]

        product = client.post(
            f"/v2/shelf/organizations/{second_id}/products",
            json={"name": "Second Product", "metadata": {}},
            headers=headers("owner2", ("shelf:write",), "test.example"),
        )
        assert product.status_code == 201
        product_id = product.json()["id"]

        outside = client.post(
            f"/v2/shelf/organizations/{first_id}/studies",
            json={"name": "Wrong Tenant Study", "quality_policy": QUALITY_POLICY},
            headers=headers("owner", ("shelf:write",), "test.example"),
        )
        assert outside.status_code == 201

        cross = client.post(
            f"/v2/shelf/organizations/{first_id}/studies/{outside.json()['id']}/products",
            json={"product_id": product_id, "position": 1},
            headers=headers("owner", ("shelf:write",), "test.example"),
        )
        assert cross.status_code == 404

        invalid = client.patch(
            f"/v2/shelf/organizations/{first_id}/studies/{outside.json()['id']}",
            json={"status": "draft"},
            headers=headers("owner", ("shelf:write",), "test.example"),
        )
        assert invalid.status_code == 409


def test_catalog_validates_private_product_metadata(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        organization_id = create_organization(client)
        response = client.post(
            f"/v2/shelf/organizations/{organization_id}/products",
            json={
                "name": "Private Image",
                "metadata": {},
                "image_object_key": "https://example.com/private.jpg",
                "image_sha256": hashlib.sha256(b"image").hexdigest(),
            },
            headers=headers(scopes=("shelf:write",)),
        )
        assert response.status_code == 422
