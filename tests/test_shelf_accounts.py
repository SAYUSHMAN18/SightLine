from fastapi.testclient import TestClient

from sightline.api.auth import issue
from sightline.api.server import Settings, create_app
from sightline.shelf.accounts import SQLiteShelfAccountStore


SECRET = "test-shelf-account-" + "x" * 32
WEBHOOK_SECRET = "w" * 32


def headers(scopes=("admin",), subject="admin"):
    token = issue(
        SECRET,
        subject,
        list(scopes),
        identity_issuer="test.example",
    )
    return {"Authorization": f"Bearer {token}"}


def make_app(tmp_path):
    return create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            shelf_account_state_path=str(tmp_path / "accounts.sqlite3"),
            environment="development",
        )
    )


def test_sqlite_account_store_creates_owner_and_manages_members(tmp_path):
    store = SQLiteShelfAccountStore(tmp_path / "accounts.sqlite3")

    organization = store.create_organization(
        "research-lab",
        "Research Lab",
        "test.example",
        "owner-1",
    )
    assert organization.role == "owner"
    assert store.membership(
        organization.id,
        "test.example",
        "owner-1",
    ) == "owner"

    member = store.add_member(
        organization.id,
        "test.example",
        "researcher-1",
        "researcher",
        "Researcher One",
    )
    assert member.role == "researcher"
    assert [item.identity_subject for item in store.list_members(organization.id)] == [
        "owner-1",
        "researcher-1",
    ]
    assert store.remove_member(
        organization.id,
        "test.example",
        "researcher-1",
    )
    assert store.membership(
        organization.id,
        "test.example",
        "researcher-1",
    ) is None
    store.close()


def test_account_store_rejects_duplicate_slug_and_last_owner_removal(tmp_path):
    store = SQLiteShelfAccountStore(tmp_path / "accounts.sqlite3")
    first = store.create_organization(
        "research-lab",
        "Research Lab",
        "test.example",
        "owner-1",
    )

    try:
        store.create_organization(
            "research-lab",
            "Duplicate",
            "test.example",
            "owner-2",
        )
    except Exception as exc:
        assert "slug already exists" in str(exc)
    else:
        raise AssertionError("duplicate organization slug was accepted")

    try:
        store.remove_member(
            first.id,
            "test.example",
            "owner-1",
        )
    except Exception as exc:
        assert "retain at least one owner" in str(exc)
    else:
        raise AssertionError("last owner was removed")
    store.close()


def test_shelf_organization_api_supports_create_list_member_and_remove(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        create = client.post(
            "/v2/shelf/organizations",
            json={"slug": "research-lab", "name": "Research Lab"},
            headers=headers(),
        )
        assert create.status_code == 201
        organization = create.json()
        organization_id = organization["id"]

        listed = client.get(
            "/v2/shelf/organizations",
            headers=headers(),
        )
        assert listed.status_code == 200
        assert listed.json()["organizations"][0]["slug"] == "research-lab"

        detail = client.get(
            f"/v2/shelf/organizations/{organization_id}",
            headers=headers(),
        )
        assert detail.status_code == 200

        added = client.post(
            f"/v2/shelf/organizations/{organization_id}/members",
            json={
                "identity_issuer": "test.example",
                "identity_subject": "researcher-1",
                "role": "researcher",
                "display_name": "Researcher One",
            },
            headers=headers(),
        )
        assert added.status_code == 201

        members = client.get(
            f"/v2/shelf/organizations/{organization_id}/members",
            headers=headers(),
        )
        assert members.status_code == 200
        assert members.json()["members"][1]["identity_subject"] == "researcher-1"

        removed = client.delete(
            (
                f"/v2/shelf/organizations/{organization_id}/members/"
                "researcher-1?identity_issuer=test.example"
            ),
            headers=headers(),
        )
        assert removed.status_code == 200
        assert removed.json() == {"removed": True}


def test_shelf_api_requires_membership_and_fails_closed_without_scope(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        create = client.post(
            "/v2/shelf/organizations",
            json={"slug": "research-lab", "name": "Research Lab"},
            headers=headers(("shelf:write",), "owner"),
        )
        assert create.status_code == 201

        read = client.get(
            "/v2/shelf/organizations",
            headers=headers(("stream:read",), "viewer"),
        )
        assert read.status_code == 403


def test_shelf_production_without_database_is_fail_closed(tmp_path):
    app = create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            environment="production",
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/v2/shelf/organizations",
            json={"slug": "research-lab", "name": "Research Lab"},
            headers=headers(("shelf:write",), "owner"),
        )
    assert response.status_code == 503
