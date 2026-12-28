import json
from pathlib import Path
from uuid import uuid4

import pytest

from scripts.issue_creative_token import main as issue_creative_token
from scripts.validate_creative_benchmark import main as validate_benchmark
from sightline.creative_qa.storage import PrivateMedia


def test_creative_benchmark_manifest_rejects_missing_artifact(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "benchmark_id": "pilot",
        "benchmark_version": "1",
        "license_spdx": "CC-BY-4.0",
        "campaign_split": "campaign",
        "speaker_split": "speaker",
        "sku_split": "sku",
        "approved_for_training": False,
        "reviewer_count": 2,
        "artifacts": [{"path": "missing.mp4", "sha256": "0" * 64}],
    }), encoding="utf-8")
    assert validate_benchmark([str(manifest)]) == 1


def test_creative_retention_dry_run_and_delete(tmp_path):
    from datetime import datetime, timezone
    from unittest.mock import MagicMock
    from sightline.creative_qa.retention import purge_creative_data

    cursor = MagicMock()
    cursor.fetchall.side_effect = [
        [{"version": uuid4(), "bytes": 123, "sha256": "a" * 64}],
        [{"id": uuid4(), "media_type": "image/png"}],
    ]
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    store = PrivateMedia(tmp_path / "private")
    counts = purge_creative_data(
        connection,
        uuid4(),
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        store,
        apply=False,
    )
    assert counts == {"exports": 1, "product_references": 1, "bytes": 123}


def test_issue_creative_token_is_scoped(capsys):
    assert issue_creative_token([
        "--secret", "x" * 32,
        "--subject", "agency-1",
        "--role", "operator",
        "--minutes", "15",
    ]) == 0
    token = capsys.readouterr().out.strip()
    assert token.count(".") == 2
