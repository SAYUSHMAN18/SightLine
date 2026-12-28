import hashlib
import json
import shutil
import subprocess
import sys
from uuid import uuid4

import pytest
import numpy as np

from creative_fixtures import make_phase2_mp4, make_product_reference
from sightline.creative_qa.contracts import BUNDLE, Brief
from sightline.creative_qa.phase2 import (
    _contains_phrase,
    _parse_segments,
    _timestamp_ms,
    analyze_phase2,
)
from sightline.creative_qa.phase4 import _estimate_offset, analyze_lip_sync


def _fake_whisper(path):
    path.write_text(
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
    return path


def test_cpu_phase2_reference_ocr_and_local_asr(tmp_path, monkeypatch):
    tesseract = shutil.which("tesseract")
    if not tesseract:
        pytest.skip("requires the local Tesseract CPU executable")
    language_list = subprocess.run(
        [tesseract, "--list-langs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if "\neng\n" not in "\n" + language_list:
        pytest.skip("requires Tesseract English language data")
    ocr_languages = "eng+hin" if "\nhin\n" in "\n" + language_list else "eng"

    reference_path = make_product_reference(tmp_path / "front.png")
    clip = make_phase2_mp4(tmp_path / "phase2.mp4", reference_path)
    reference_id = uuid4()
    whisper = _fake_whisper(tmp_path / "fake-whisper.py")
    model = tmp_path / "ggml-small.bin"
    model.write_bytes(b"test-only placeholder model")
    monkeypatch.setenv("CREATIVE_WHISPER_CLI", str(whisper))
    monkeypatch.setenv("CREATIVE_WHISPER_MODEL", str(model))
    monkeypatch.setenv("CREATIVE_TESSERACT_PATH", tesseract)
    brief = Brief(
        product_reference_ids=[reference_id],
        transcribe_speech=True,
        speech_language="auto",
        required_speech_text=["Keep your skin hydrated"],
        ocr_language=ocr_languages,
        required_on_screen_text=["SPECIAL OFFER", "50 ML"],
        minimum_product_reveal_seconds=1.5,
        reframe_safe_margin=0.05,
        max_caption_overlap_seconds=0.5,
        caption_region_top=0.0,
    )
    reference = {
        "id": str(reference_id),
        "name": "SKU 42",
        "sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "path": str(reference_path),
    }

    output = tmp_path / "report.json"
    request = {
        "rules": brief.model_dump(mode="json"),
        "references": [reference],
        "bundle": BUNDLE,
    }
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "sightline.creative_qa.decode",
            str(clip),
            str(output),
        ],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    checks = {check["rule"]: check for check in report["checks"]}

    assert report["bundle"] == BUNDLE
    assert report["decision"] == "review"
    assert {check["rule"] for check in report["checks"]} >= {
        "dimensions",
        "duration",
        "audio_track",
        "product_identity",
        "speech_transcription",
        "speech_script",
        "on_screen_text",
        "product_reveal",
        "reframe_integrity",
        "caption_overlap",
    }
    assert checks["product_identity"]["status"] == "review"
    product_candidates = checks["product_identity"]["observed"]["candidates"]
    assert any(candidate["product"] == "SKU 42" for candidate in product_candidates)
    assert product_candidates[0]["bounds_normalized"]["width"] > 0.4
    assert checks["product_reveal"]["status"] == "review"
    assert checks["product_reveal"]["observed"]["qualified_reveals"]
    assert checks["reframe_integrity"]["status"] == "review"
    assert not checks["reframe_integrity"]["observed"]["outside_safe_area"]
    assert checks["caption_overlap"]["status"] == "review"
    assert checks["speech_transcription"]["status"] == "review", (
        checks["speech_transcription"]["reason"]
    )
    assert checks["speech_transcription"]["observed"]["model"] == "ggml-small.bin"
    assert checks["speech_transcription"]["evidence"][0]["start_ms"] == 500
    assert checks["speech_script"]["status"] == "pass"
    assert checks["on_screen_text"]["status"] == "pass", (
        checks["on_screen_text"]["reason"]
    )
    assert checks["on_screen_text"]["evidence"][0]["mean_confidence"] >= 30


def test_phrase_checks_require_word_boundaries():
    assert _contains_phrase("Special offer: 50 ml", "50 ML")
    assert not _contains_phrase("Category 50 ml", "cat")


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -1, "00:00:NaN", "00:00:-1"],
)
def test_invalid_whisper_timestamps_are_ignored(value):
    assert _timestamp_ms(value) is None


def test_blank_whisper_segments_are_ignored():
    assert _parse_segments(
        {
            "transcription": [
                {
                    "text": " ",
                    "timestamps": {"from": "00:00:01.000", "to": "00:00:02.000"},
                }
            ]
        },
        0,
    ) == []


def test_brief_requires_transcription_when_a_spoken_phrase_is_required():
    with pytest.raises(ValueError, match="Enable speech transcription"):
        Brief(required_speech_text=["Hello"])


def test_missing_whisper_runtime_is_explicitly_not_assessable(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not decoded when no product/OCR is requested")
    monkeypatch.delenv("CREATIVE_WHISPER_CLI", raising=False)
    monkeypatch.delenv("CREATIVE_WHISPER_MODEL", raising=False)
    check = analyze_phase2(
        clip,
        Brief(transcribe_speech=True),
        [],
    )[0]
    assert check["rule"] == "speech_transcription"
    assert check["status"] == "not_assessable"
    assert "local Whisper.cpp" in check["reason"]


def test_lip_sync_synthetic_no_face_is_explicitly_not_assessable(tmp_path):
    clip = make_phase2_mp4(
        tmp_path / "lip-sync-no-face.mp4",
        make_product_reference(tmp_path / "lip-sync-reference.png"),
    )
    check = analyze_lip_sync(clip, Brief(check_lip_sync=True))
    assert check["rule"] == "lip_sync"
    assert check["status"] == "not_assessable"
    assert "face" in check["reason"].lower()


def test_lip_sync_brief_requires_audio():
    with pytest.raises(ValueError, match="require the selected audio track"):
        Brief(check_lip_sync=True, require_audio=False)


def test_lip_sync_window_estimator_reports_positive_audio_lag():
    bins = np.arange(60)
    mouth = np.abs(np.sin(bins * 0.35))
    audio = np.roll(mouth, 2)
    result = _estimate_offset(mouth, audio)
    assert result is not None
    assert result["offset_ms"] == 200
