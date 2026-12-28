import pytest

from creative_fixtures import make_mp4
from sightline.creative_qa.contracts import Brief
from sightline.creative_qa.technical import analyze, InvalidMedia


def lookup(report):
    return {check["rule"]: check for check in report["checks"]}


def test_private_media_delete_is_tenant_scoped(tmp_path):
    from uuid import uuid4
    from sightline.creative_qa.storage import PrivateMedia

    store = PrivateMedia(tmp_path / "private")
    org = uuid4()
    version = uuid4()
    media = store.path(org, version)
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"test")
    store.delete_campaign(org, [version], [])
    assert not media.exists()


def test_clean_and_corrupt_exports(tmp_path):
    good = make_mp4(tmp_path / "clean.mp4")
    rules = Brief(width=160, height=96, min_seconds=4, max_seconds=6)
    clean = analyze(good, rules)
    assert clean["decision"] == "pass"
    assert lookup(clean)["av_timeline"]["status"] == "pass"
    good.write_bytes(b"abcdefghijkl")
    with pytest.raises(InvalidMedia):
        analyze(good, rules)


def test_cpu_signals_and_timestamped_evidence(tmp_path):
    bad = make_mp4(tmp_path / "defects.mp4", broken=True)
    report = analyze(bad, Brief(width=192, height=96))
    checks = lookup(report)
    assert report["decision"] == "fail"
    assert checks["dimensions"]["status"] == "fail"
    (black,) = checks["black"]["intervals"]
    assert 950 <= black["start_ms"] <= 1050 and 1950 <= black["end_ms"] <= 2050
    (freeze,) = checks["freeze"]["intervals"]
    assert freeze["end_ms"] - freeze["start_ms"] >= 1900
    (silence,) = checks["silence"]["intervals"]
    assert 1980 <= silence["start_ms"] <= 2150


def test_timestamp_offset_and_vfr_use_presentation_time(tmp_path):
    video = make_mp4(
        tmp_path / "delayed.mp4", delay=0.4, variable=True, second_delay=0.8
    )
    report = analyze(video, Brief(audio_stream=1))
    assert 0.68 <= report["timeline"]["audio_start_minus_video_ms"] / 1000 <= 0.84
    assert report["timeline"]["video_end_ms"] > 6500
    assert lookup(report)["av_timeline"]["status"] == "review"


def test_missing_audio_belongs_to_its_own_result(tmp_path):
    path = make_mp4(tmp_path / "silent.mp4", audio=False)
    checks = lookup(analyze(path, Brief(require_audio=True)))
    assert checks["audio_track"]["status"] == "fail"
    assert checks["silence"]["status"] == "not_assessable"
    assert analyze(path, Brief(require_audio=False))["decision"] == "pass"


def test_uses_display_rotation_for_delivery_dimensions(tmp_path):
    path = make_mp4(tmp_path / "portrait.mp4", rotation=90)
    report = analyze(path, Brief(width=96, height=160))
    assert lookup(report)["dimensions"]["status"] == "pass"
