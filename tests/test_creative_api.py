import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

from creative_fixtures import make_mp4, make_phase2_mp4, make_product_reference
from sightline.api.auth import issue
from sightline.creative_qa.api import create_creative_app
from sightline.creative_qa.jobs import claim, finish, run_one
from sightline.creative_qa.storage import PrivateMedia

SECRET = "creative-qa-disposable-test-" + "y" * 32
ROOT = "/api/creative/v1/organizations"
pytestmark = pytest.mark.skipif(
    not os.getenv("CREATIVE_TEST_APP_DSN"), reason="requires disposable PostgreSQL"
)


def auth(subject, scopes):
    return {
        "Authorization": "Bearer "
        + issue(SECRET, subject, scopes, identity_issuer="creative-test")
    }


@pytest.fixture
def studio(tmp_path):
    app_dsn = os.environ["CREATIVE_TEST_APP_DSN"]
    worker = os.environ["CREATIVE_TEST_WORKER_DSN"]
    store = PrivateMedia(tmp_path / "private")
    app = create_creative_app(app_dsn, store, secret=SECRET)
    with TestClient(app) as c:
        owner = auth("owner-" + uuid4().hex, ["admin"])

        def post(path, expected=201, **kwargs):
            result = c.post(path, headers=owner, **kwargs)
            assert result.status_code == expected, result.text
            return result.json()

        org = post(ROOT, json={"name": "Test org", "slug": "creative-" + uuid4().hex})[
            "id"
        ]
        campaign = post(f"{ROOT}/{org}/campaigns", json={"name": "Test campaign"})["id"]
        base = f"{ROOT}/{org}/campaigns/{campaign}"
        brief = post(base + "/briefs", json={"width": 160, "height": 96})["id"]
        yield c, owner, worker, store, base, brief, post, org, campaign


def test_private_ingest_revision_reports_and_duplicate_enqueue(studio, tmp_path):
    c, owner, worker, store, base, brief, post, org, campaign = studio
    assert c.get("/readyz").status_code == 200
    assert c.get(base, headers=auth("outsider", ["creative:read"])).status_code == 403
    assert c.get(base).status_code == 401
    for content, code in [(b"ABCD0000abcd", 422), (b"xy", 422)]:
        assert (
            c.post(
                base + "/exports?label=bad.mp4",
                content=content,
                headers={**owner, "Content-Type": "video/mp4"},
            ).status_code
            == code
        )
    original = make_mp4(tmp_path / "original.mp4", broken=True)
    revised = make_mp4(tmp_path / "revised.mp4")
    job_ids = []
    previous = None
    for idx, source in enumerate((original, revised)):
        params = {"label": source.name}
        if idx:
            params["revision_of"] = previous
        asset = c.post(
            base + "/exports",
            params=params,
            content=source.read_bytes(),
            headers={**owner, "Content-Type": "video/mp4"},
        ).json()
        assert "version" in asset, asset
        previous = asset["version"]
        assert store.path(org, asset["version"]).is_file()
        payload = {"version": asset["version"], "brief": brief}
        job = post(base + "/jobs", 202, json=payload)
        assert post(base + "/jobs", 202, json=payload)["id"] == job["id"]
        assert run_one(worker, store)
        job_ids.append(job["id"])
    before = c.get(base + "/jobs/" + job_ids[0], headers=owner).json()
    after = c.get(base + "/jobs/" + job_ids[1], headers=owner).json()
    assert (
        before["result"]["decision"] == "review"
        and after["result"]["decision"] == "pass"
    ), (before, after)
    assert {
        r["rule"]
        for r in after["comparison"]
        if r["before"] == "review" and r["after"] == "pass"
    } == {"black", "freeze", "silence"}
    media = base + "/exports/" + asset["version"] + "/media"
    assert c.get(media, headers=auth("outsider", ["creative:read"])).status_code == 403
    part = c.get(media, headers={**owner, "Range": "bytes=0-11"})
    assert part.status_code == 206 and part.content[4:8] == b"ftyp"
    evidence_link = c.post(
        base + "/exports/" + asset["version"] + "/evidence-link",
        headers=owner,
    )
    assert evidence_link.status_code == 201
    signed = c.get(evidence_link.json()["url"])
    assert signed.status_code == 200
    audit = c.get(base + "/audit", headers=owner)
    assert audit.status_code == 200
    assert any(
        event["action"] == "creative.evidence_link.issued"
        for event in audit.json()["events"]
    )
    assert not run_one(worker, store)
    usage = c.get(base + "/usage", headers=owner)
    assert usage.status_code == 200
    assert usage.json()["exports"]["count"] == 2
    assert usage.json()["jobs"]["complete"] == 2
    csv = c.get(base + "/reports.csv", headers=owner)
    assert csv.status_code == 200
    assert csv.headers["content-type"].startswith("text/csv")
    assert "job_id,export_version,label" in csv.text
    assert "dimensions" in csv.text
    pdf = c.get(base + "/reports.pdf", headers=owner)
    assert pdf.status_code == 200
    assert pdf.headers["content-type"].startswith("application/pdf")
    assert pdf.content.startswith(b"%PDF-1.4")


def test_reclaims_lost_lease_without_stale_result(studio, tmp_path):
    c, owner, worker, store, base, brief, post, org, _ = studio
    clip = make_mp4(tmp_path / "clip.mp4")
    asset = c.post(
        base + "/exports?label=test",
        content=clip.read_bytes(),
        headers={**owner, "Content-Type": "video/mp4"},
    ).json()
    assert "version" in asset, asset
    job = post(base + "/jobs", 202, json={"version": asset["version"], "brief": brief})
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(lambda _: claim(worker), range(2)))
    (old,) = [item for item in claims if item is not None]
    assert str(old["id"]) == job["id"]
    with psycopg.connect(worker) as db:
        db.execute(
            "UPDATE creative.jobs SET lease_until=now()-interval '1 second' WHERE org=%s AND id=%s",
            (old["org"], old["id"]),
        )
    assert run_one(worker, store)
    assert not finish(worker, old, error="stale")
    assert (
        c.get(base + "/jobs/" + job["id"], headers=owner).json()["state"] == "complete"
    )


def test_delete_campaign_purges_database_and_private_media(studio, tmp_path):
    c, owner, worker, store, base, brief, post, org, campaign = studio
    clip = make_mp4(tmp_path / "delete.mp4")
    asset = c.post(
        base + "/exports?label=delete",
        content=clip.read_bytes(),
        headers={**owner, "Content-Type": "video/mp4"},
    ).json()
    media = store.path(org, asset["version"])
    assert media.is_file()
    deleted = c.delete(base, headers=owner)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert not media.exists()
    assert c.get(base, headers=owner).status_code == 404


def test_invalid_media_is_terminal_and_never_passes(studio):
    c, owner, worker, store, base, brief, post, *_ = studio
    asset = c.post(
        base + "/exports?label=broken",
        content=b"0000ftypfake",
        headers={**owner, "Content-Type": "video/mp4"},
    ).json()
    assert "version" in asset, asset
    job = post(base + "/jobs", 202, json={"version": asset["version"], "brief": brief})
    assert run_one(worker, store)
    report = c.get(base + "/jobs/" + job["id"], headers=owner).json()
    assert (report["state"], report["result"], report["error_code"]) == (
        "error",
        None,
        "unsupported_or_corrupt_media",
    )


def test_phase2_reference_ocr_and_local_asr_worker(studio, tmp_path, monkeypatch):
    c, owner, worker, store, base, _, post, *_ = studio
    tesseract = shutil.which("tesseract")
    if not tesseract:
        pytest.skip("requires Tesseract CPU OCR")
    languages = subprocess.run(
        [tesseract, "--list-langs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if "\neng\n" not in "\n" + languages:
        pytest.skip("requires Tesseract English language data")

    whisper = tmp_path / "fake-whisper.py"
    whisper.write_text(
        """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
if "-ng" not in args or args[args.index("-t") + 1] != "2":
    raise SystemExit(3)
audio = Path(args[args.index("-f") + 1])
if not audio.read_bytes().startswith(b"RIFF"):
    raise SystemExit(4)
output = Path(args[args.index("-of") + 1]).with_suffix(".json")
output.write_text(json.dumps({
    "result": {"language": "en"},
    "transcription": [{
        "timestamps": {"from": "00:00:00.500", "to": "00:00:02.000"},
        "text": "Keep your skin hydrated",
    }],
}))
""",
        encoding="utf-8",
    )
    model = tmp_path / "fixture-model.bin"
    model.write_bytes(b"test-only placeholder model")
    monkeypatch.setenv("CREATIVE_WHISPER_CLI", str(whisper))
    monkeypatch.setenv("CREATIVE_WHISPER_MODEL", str(model))
    monkeypatch.setenv("CREATIVE_TESSERACT_PATH", tesseract)

    reference_path = make_product_reference(tmp_path / "front.png")
    reference = c.post(
        base + "/product-references?name=SKU+42",
        content=reference_path.read_bytes(),
        headers={**owner, "Content-Type": "image/png"},
    )
    assert reference.status_code == 201, reference.text
    brief = post(
        base + "/briefs",
        json={
            "product_reference_ids": [reference.json()["id"]],
            "transcribe_speech": True,
            "speech_language": "auto",
            "required_speech_text": ["Keep your skin hydrated"],
            "ocr_language": "eng",
            "required_on_screen_text": ["SPECIAL OFFER", "50 ML"],
            "minimum_product_reveal_seconds": 1.5,
            "reframe_safe_margin": 0.05,
            "max_caption_overlap_seconds": 0.5,
            "check_lip_sync": True,
        },
    )
    clip = make_phase2_mp4(tmp_path / "phase2.mp4", reference_path)
    asset = c.post(
        base + "/exports?label=phase2-fixture.mp4",
        content=clip.read_bytes(),
        headers={**owner, "Content-Type": "video/mp4"},
    ).json()
    job = post(
        base + "/jobs",
        202,
        json={"version": asset["version"], "brief": brief["id"]},
    )

    assert run_one(worker, store)
    report = c.get(base + "/jobs/" + job["id"], headers=owner).json()["result"]
    checks = {check["rule"]: check for check in report["checks"]}
    assert report["decision"] == "review"
    assert checks["product_identity"]["status"] == "review"
    assert checks["product_identity"]["observed"]["candidates"]
    assert checks["speech_transcription"]["observed"]["transcript"] == "Keep your skin hydrated"
    assert checks["speech_script"]["status"] == "pass"
    assert checks["on_screen_text"]["status"] == "pass"
    assert checks["product_reveal"]["status"] == "review"
    assert checks["product_reveal"]["observed"]["qualified_reveals"]
    assert checks["reframe_integrity"]["status"] == "review"
    assert checks["caption_overlap"]["status"] == "review"
    assert "av_timeline" in checks
    assert checks["lip_sync"]["status"] == "not_assessable"
