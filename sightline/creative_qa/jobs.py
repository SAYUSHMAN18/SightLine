"""PostgreSQL job claims and lease fencing for independent CPU workers."""

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .contracts import (
    BUNDLE,
    LEGACY_BUNDLE,
    MAX_BYTES,
    MAX_REFERENCE_BYTES,
    PREVIOUS_BUNDLE,
    Brief,
)

MAX_ATTEMPTS = 3
LEASE_SECONDS = 1260
DECODE_SECONDS = 1200
SUPPORTED_BUNDLES = (BUNDLE, PREVIOUS_BUNDLE, LEGACY_BUNDLE)


@contextmanager
def connect(dsn, org=None):
    with psycopg.connect(
        dsn,
        connect_timeout=5,
        row_factory=dict_row,
        options="-c statement_timeout=8000 -c lock_timeout=5000",
    ) as db:
        if org is not None:
            db.execute(
                "SELECT set_config('shelf.organization_id', %s, true)", (str(org),)
            )
        yield db


def claim(dsn):
    with connect(dsn) as db:
        lease = uuid4()
        db.execute(
            """UPDATE creative.jobs SET state='error',error_code='retry_limit',lease=NULL,
                   lease_until=NULL,updated_at=now()
                   WHERE bundle=ANY(%s) AND state='running' AND lease_until<=now() AND attempts>=%s""",
            (list(SUPPORTED_BUNDLES), MAX_ATTEMPTS),
        )
        return db.execute(
            """WITH next AS (
            SELECT org,id FROM creative.jobs WHERE bundle=ANY(%s) AND attempts<%s
               AND (state='queued' OR (state='running' AND lease_until<=now()))
            ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1
        )
        UPDATE creative.jobs j SET state='running',attempts=j.attempts+1,lease=%s,
            lease_until=now()+%s*interval '1 second',updated_at=now()
        FROM next WHERE j.org=next.org AND j.id=next.id RETURNING j.*
        """,
            (list(SUPPORTED_BUNDLES), MAX_ATTEMPTS, lease, LEASE_SECONDS),
        ).fetchone()


def finish(dsn, job, *, result=None, error=None, retry=False):
    if (result is None) == (error is None):
        raise ValueError("Supply a result or error")
    if result is not None:
        state = "complete"
    elif retry and job["attempts"] < MAX_ATTEMPTS:
        state = "queued"
    else:
        state = "error"
    with connect(dsn) as db:
        cursor = db.execute(
            """UPDATE creative.jobs SET state=%s,result=%s,error_code=%s,
            lease=NULL,lease_until=NULL,updated_at=now() WHERE org=%s AND id=%s
            AND state='running' AND lease=%s AND lease_until>now()""",
            (
                state,
                Jsonb(result) if result is not None else None,
                error,
                job["org"],
                job["id"],
                job["lease"],
            ),
        )
        return cursor.rowcount == 1


def _verified(path, asset):
    if path.stat().st_size != asset["bytes"] or asset["bytes"] > MAX_BYTES:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == asset["sha256"]


def run_one(dsn, store):
    job = claim(dsn)
    if job is None:
        return False
    with connect(dsn, job["org"]) as db:
        asset = db.execute(
            "SELECT bytes,sha256 FROM creative.exports WHERE org=%s AND campaign=%s AND version=%s",
            (job["org"], job["campaign"], job["version"]),
        ).fetchone()
        brief_row = db.execute(
            "SELECT rules FROM creative.briefs WHERE org=%s AND campaign=%s AND id=%s",
            (job["org"], job["campaign"], job["brief"]),
        ).fetchone()
        rules = Brief.model_validate(brief_row["rules"]) if brief_row else None
        references = []
        if rules and rules.product_reference_ids:
            references = db.execute(
                """SELECT id,name,media_type,bytes,sha256 FROM creative.product_references
                   WHERE org=%s AND campaign=%s AND id=ANY(%s)""",
                (job["org"], job["campaign"], rules.product_reference_ids),
            ).fetchall()
    path = store.path(job["org"], job["version"])
    try:
        if not asset or not rules or not _verified(path, asset):
            finish(dsn, job, error="integrity_failed")
            return True
        if len(references) != len(rules.product_reference_ids):
            finish(dsn, job, error="reference_integrity_failed")
            return True
        reference_inputs = []
        for reference in references:
            if reference["bytes"] > MAX_REFERENCE_BYTES:
                finish(dsn, job, error="reference_integrity_failed")
                return True
            reference_path = store.reference_path(
                job["org"], reference["id"], reference["media_type"]
            )
            if not _verified(reference_path, reference):
                finish(dsn, job, error="reference_integrity_failed")
                return True
            reference_inputs.append(
                {
                    "id": str(reference["id"]),
                    "name": reference["name"],
                    "sha256": reference["sha256"],
                    "path": str(reference_path),
                }
            )
        # Give the codec process a small input, a time limit and no service secrets.
        allowed = {
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "TMPDIR",
            "PYTHONPATH",
            "LD_LIBRARY_PATH",
            "CREATIVE_WHISPER_CLI",
            "CREATIVE_WHISPER_MODEL",
            "CREATIVE_TESSERACT_PATH",
            "TESSDATA_PREFIX",
        }
        env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory(prefix="creative-decode-") as folder:
            output = Path(folder) / "result.json"
            started = time.perf_counter()
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "sightline.creative_qa.decode",
                    str(path),
                    str(output),
                ],
                input=json.dumps(
                    {
                        "rules": rules.model_dump(mode="json"),
                        "references": reference_inputs,
                        "bundle": job["bundle"],
                    }
                ),
                text=True,
                encoding="utf-8",
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=DECODE_SECONDS,
                check=False,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            if result.returncode:
                finish(
                    dsn,
                    job,
                    error="unsupported_or_corrupt_media"
                    if result.returncode == 2
                    else "decoder_error",
                )
                return True
            if output.stat().st_size > 1_000_000:
                raise ValueError("Report exceeds its output budget")
            payload = json.loads(output.read_text(encoding="utf-8"))
            payload["worker"] = {
                "wall_ms": elapsed_ms,
                "scratch_bytes": sum(
                    file.stat().st_size
                    for file in Path(folder).rglob("*")
                    if file.is_file()
                ),
                "cpu_threads": 2,
                "bundle": payload.get("bundle"),
            }
        finish(dsn, job, result=payload)
    except subprocess.TimeoutExpired:
        finish(dsn, job, error="decode_time_limit")
    except FileNotFoundError:
        finish(dsn, job, error="media_unavailable", retry=True)
    except (OSError, ValueError):
        finish(dsn, job, error="worker_error", retry=True)
    return True
