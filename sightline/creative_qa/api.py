"""Separate Creative QA API and operator browser."""

from contextlib import asynccontextmanager
import hashlib
import logging
import os
from pathlib import Path
import shutil
import tempfile
import csv
import io
import hmac
import time
import json
from typing import Literal
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from sightline.api.auth import (
    AuthError,
    AuthUnavailable,
    Authenticator,
    SQLiteRevocationStore,
)
from sightline.shelf.accounts import PostgreSQLShelfAccountStore, ShelfAccountStoreError
from .contracts import BUNDLE, MAX_BYTES, MAX_REFERENCE_BYTES, Brief
from .jobs import connect
from .storage import native_path

PAGES = Path(__file__).with_name("web")
ORG = "/api/creative/v1/organizations"
BASE = ORG + "/{org}/campaigns"
CAMPAIGN = BASE + "/{campaign}"
log = logging.getLogger(__name__)


class Campaign(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=120)


class Workspace(Campaign):
    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,62}$")


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brief: UUID
    version: UUID


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["approved", "changes_requested"]
    note: str = Field(min_length=1, max_length=1000)


def compare_reports(before, after):
    """Compare like-for-like rules. A changed brief requires a separate comparison."""
    old = {item["rule"]: item for item in before["checks"]}
    changes = []
    for item in after["checks"]:
        previous = old.get(item["rule"])
        if previous:
            changes.append(
                {
                    "rule": item["rule"],
                    "before": previous["status"],
                    "after": item["status"],
                    "before_observed": previous["observed"],
                    "after_observed": item["observed"],
                }
            )
    return changes


def audit_event(db, org, issuer, subject, action, details):
    db.execute(
        """INSERT INTO creative.audit_events
           (org,id,actor_issuer,actor_subject,action,details)
           VALUES (%s,%s,%s,%s,%s,%s)""",
        (org, uuid4(), issuer, subject, action, Jsonb(details)),
    )


def evidence_signature(secret, org, campaign, version, expires):
    payload = f"{org}:{campaign}:{version}:{expires}".encode("ascii")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def simple_pdf(lines):
    escaped = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in lines[:45]
    ]
    stream_lines = ["BT", "/F1 9 Tf", "14 800 Td", "16 TL"]
    for index, line in enumerate(escaped):
        stream_lines.append(f"({' ' * 0 if index == 0 else ''}{line}) Tj")
        stream_lines.append("T*")
    stream_lines.append("ET")
    stream = ("\n".join(stream_lines)).encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream + b"\nendstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode("ascii"))
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def create_creative_app(dsn, store, *, secret, auth_state=None, production=False):
    accounts = PostgreSQLShelfAccountStore(dsn)
    if production and not auth_state:
        raise ValueError("A persistent auth state is required in production")
    auth = Authenticator(
        secret, SQLiteRevocationStore(auth_state) if auth_state else None
    )

    @asynccontextmanager
    async def lifespan(app):
        yield
        auth.close()
        accounts.close()

    app = FastAPI(
        title="SightLine Creative QA",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def protections(request, call_next):
        is_upload = request.method == "POST" and request.url.path.endswith("/exports")
        is_reference_upload = (
            request.method == "POST"
            and request.url.path.endswith("/product-references")
        )
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if (
                not length.isascii()
                or not length.isdecimal()
                or len(length) > 10
                or "transfer-encoding" in request.headers
            ):
                return JSONResponse({"detail": "Content-Length required"}, 411)
            limit = (
                MAX_BYTES
                if is_upload
                else MAX_REFERENCE_BYTES
                if is_reference_upload
                else 16384
            )
            if int(length) > limit:
                return JSONResponse({"detail": "Request exceeds size limit"}, 413)
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "private, no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
                "Content-Security-Policy": "default-src 'self'; img-src 'self'; media-src 'self' blob:; "
                "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            }
        )
        return response

    @app.exception_handler(psycopg.Error)
    @app.exception_handler(ShelfAccountStoreError)
    async def database_error(_request, _exc):
        return JSONResponse({"detail": "Creative QA data temporarily unavailable"}, 503)

    def principal(scope):
        def identify(authorization: str | None = Header(default=None)):
            scheme, _, token = (authorization or "").partition(" ")
            if scheme.lower() != "bearer":
                raise HTTPException(401, "Bearer token required")
            try:
                return auth.verify(token, scope)
            except AuthUnavailable as exc:
                raise HTTPException(503, "Authentication unavailable") from exc
            except AuthError as exc:
                raise HTTPException(
                    403 if "missing scope" in str(exc) else 401,
                    "Invalid credentials or scope",
                ) from exc

        return identify

    def identity(who):
        issuer = who.get("identity_issuer")
        return issuer if isinstance(issuer, str) and issuer else "sightline-dev", who[
            "sub"
        ]

    def access(org, who, writable=False):
        role = accounts.membership(str(org), *identity(who))
        if not role or (writable and role not in {"owner", "admin", "researcher"}):
            raise HTTPException(403, "Workspace access required")

    read = Depends(principal("creative:read"))
    write = Depends(principal("creative:write"))

    @app.get("/")
    def index():
        return RedirectResponse("/creative")

    @app.get("/creative")
    def studio():
        return FileResponse(PAGES / "index.html")

    @app.get("/creative/static/{asset}")
    def static(asset: str):
        if asset not in {"studio.js", "studio.css"}:
            raise HTTPException(404)
        return FileResponse(PAGES / asset)

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/readyz")
    def ready():
        if not auth.ready():
            raise HTTPException(503, "Authentication unavailable")
        with connect(dsn) as db:
            db.execute("SELECT id FROM creative.jobs LIMIT 0")
            db.execute("SELECT id FROM creative.briefs LIMIT 0")
            db.execute("SELECT id FROM creative.product_references LIMIT 0")
            db.execute("SELECT id FROM creative.audit_events LIMIT 0")
        return {"status": "ready", "bundle": BUNDLE}

    @app.get(ORG)
    def list_orgs(who=read):
        return accounts.list_organizations(*identity(who))

    @app.post(ORG, status_code=201)
    def create_org(body: Workspace, who=Depends(principal("admin"))):
        try:
            return accounts.create_organization(body.slug, body.name, *identity(who))
        except ShelfAccountStoreError as exc:
            if "already exists" in str(exc):
                raise HTTPException(409, "Workspace slug is in use") from exc
            raise

    @app.get(BASE)
    def list_campaigns(org: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            return db.execute(
                "SELECT id,name FROM creative.campaigns WHERE org=%s ORDER BY created_at DESC LIMIT 100",
                (org,),
            ).fetchall()

    @app.post(BASE, status_code=201)
    def create_campaign(org: UUID, body: Campaign, who=write):
        access(org, who, True)
        with connect(dsn, org) as db:
            row = db.execute(
                "INSERT INTO creative.campaigns(org,id,name) VALUES (%s,%s,%s) RETURNING id,name",
                (org, uuid4(), body.name),
            ).fetchone()
            issuer, subject = identity(who)
            audit_event(db, org, issuer, subject, "creative.campaign.created", {"campaign": str(row["id"]), "name": row["name"]})
            return row

    def campaign_exists(db, org, campaign):
        if not db.execute(
            "SELECT 1 FROM creative.campaigns WHERE org=%s AND id=%s", (org, campaign)
        ).fetchone():
            raise HTTPException(404, "Campaign not found")

    @app.get(CAMPAIGN)
    def project(org: UUID, campaign: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
            return {
                "briefs": db.execute(
                    "SELECT id,rules,created_at FROM creative.briefs WHERE org=%s AND campaign=%s ORDER BY created_at DESC LIMIT 100",
                    (org, campaign),
                ).fetchall(),
                "exports": db.execute(
                    "SELECT version,label,revision_of,bytes FROM creative.exports WHERE org=%s AND campaign=%s ORDER BY created_at DESC LIMIT 100",
                    (org, campaign),
                ).fetchall(),
                "product_references": db.execute(
                    """SELECT id,name,media_type,bytes,created_at FROM creative.product_references
                       WHERE org=%s AND campaign=%s ORDER BY created_at DESC LIMIT 100""",
                    (org, campaign),
                ).fetchall(),
                "jobs": db.execute(
                    "SELECT id,version,brief,state FROM creative.jobs WHERE org=%s AND campaign=%s ORDER BY created_at DESC LIMIT 100",
                    (org, campaign),
                ).fetchall(),
            }

    @app.get(CAMPAIGN + "/usage")
    def campaign_usage(org: UUID, campaign: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
            exports = db.execute(
                """SELECT count(*) AS count, coalesce(sum(bytes),0) AS bytes
                   FROM creative.exports WHERE org=%s AND campaign=%s""",
                (org, campaign),
            ).fetchone()
            jobs = db.execute(
                """SELECT count(*) AS count,
                    count(*) FILTER (WHERE state='complete') AS complete,
                    count(*) FILTER (WHERE state='running') AS running,
                    count(*) FILTER (WHERE state='queued') AS queued,
                    count(*) FILTER (WHERE state='error') AS error
                   FROM creative.jobs WHERE org=%s AND campaign=%s""",
                (org, campaign),
            ).fetchone()
            reviews = db.execute(
                """SELECT count(*) AS count,
                    count(*) FILTER (WHERE decision='approved') AS approved,
                    count(*) FILTER (WHERE decision='changes_requested') AS changes_requested
                   FROM creative.review_decisions r
                   JOIN creative.jobs j ON j.org=r.org AND j.id=r.job
                   WHERE r.org=%s AND j.campaign=%s""",
                (org, campaign),
            ).fetchone()
        return {
            "exports": exports,
            "jobs": jobs,
            "review_signoffs": reviews,
        }

    @app.get(CAMPAIGN + "/audit")
    def campaign_audit(org: UUID, campaign: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
            rows = db.execute(
                """SELECT id,actor_issuer,actor_subject,action,details,created_at
                   FROM creative.audit_events
                   WHERE org=%s
                     AND coalesce(details->>'campaign','')=%s
                   ORDER BY created_at DESC,id LIMIT 200""",
                (org, str(campaign)),
            ).fetchall()
        return {"events": rows}

    @app.get(CAMPAIGN + "/reports.csv")
    def campaign_report_csv(org: UUID, campaign: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
            rows = db.execute(
                """SELECT j.id,j.version,j.brief,j.bundle,j.state,j.error_code,j.result,
                          e.label,e.revision_of,e.bytes,e.sha256,
                          b.rules
                   FROM creative.jobs j
                   JOIN creative.exports e USING(org,campaign,version)
                   JOIN creative.briefs b ON b.org=j.org AND b.campaign=j.campaign AND b.id=j.brief
                   WHERE j.org=%s AND j.campaign=%s
                   ORDER BY j.created_at,j.id""",
                (org, campaign),
            ).fetchall()
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow([
            "job_id","export_version","label","revision_of","brief_id","bundle",
            "state","decision","error_code","bytes","sha256","rule","status",
            "expected","observed","reason",
        ])
        for row in rows:
            result = row["result"] or {}
            checks = result.get("checks") or []
            if not checks:
                writer.writerow([
                    row["id"],row["version"],row["label"],row["revision_of"],
                    row["brief"],row["bundle"],row["state"],"",row["error_code"],
                    row["bytes"],row["sha256"],"","","","",
                ])
                continue
            for check in checks:
                writer.writerow([
                    row["id"],row["version"],row["label"],row["revision_of"],
                    row["brief"],row["bundle"],row["state"],result.get("decision"),
                    row["error_code"],row["bytes"],row["sha256"],
                    check.get("rule"),check.get("status"),
                    json.dumps(check.get("expected"), sort_keys=True, ensure_ascii=False),
                    json.dumps(check.get("observed"), sort_keys=True, ensure_ascii=False),
                    check.get("reason",""),
                ])
        return PlainTextResponse(
            output.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="creative-{campaign}.csv"'
                )
            },
        )

    @app.get(CAMPAIGN + "/reports.pdf")
    def campaign_report_pdf(org: UUID, campaign: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
            rows = db.execute(
                """SELECT j.id,j.state,j.result,e.label
                   FROM creative.jobs j
                   JOIN creative.exports e USING(org,campaign,version)
                   WHERE j.org=%s AND j.campaign=%s
                   ORDER BY j.created_at,j.id""",
                (org, campaign),
            ).fetchall()
        lines = [f"SightLine Creative QA · campaign {campaign}", ""]
        for row in rows:
            result = row["result"] or {}
            lines.append(
                f"{row['label']} · job {str(row['id'])[:8]} · "
                f"{row['state']} · {result.get('decision','unknown')}"
            )
            for check in result.get("checks", []):
                lines.append(
                    f"  {check['rule']} · {check['status']} · "
                    f"{str(check.get('reason',''))[:100]}"
                )
        pdf = simple_pdf(lines)
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={
                "Content-Disposition":
                f'attachment; filename="creative-{campaign}.pdf"'
            },
        )

    @app.delete(CAMPAIGN, status_code=200)
    def delete_campaign(org: UUID, campaign: UUID, who=write):
        access(org, who, True)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
            issuer, subject = identity(who)
            audit_event(
                db,
                org,
                issuer,
                subject,
                "creative.campaign.deleted",
                {"campaign": str(campaign)},
            )
            versions = [
                row["version"]
                for row in db.execute(
                    "SELECT version FROM creative.exports WHERE org=%s AND campaign=%s",
                    (org, campaign),
                ).fetchall()
            ]
            references = db.execute(
                "SELECT id,media_type FROM creative.product_references WHERE org=%s AND campaign=%s",
                (org, campaign),
            ).fetchall()
            job_ids = [
                row["id"]
                for row in db.execute(
                    "SELECT id FROM creative.jobs WHERE org=%s AND campaign=%s",
                    (org, campaign),
                ).fetchall()
            ]
            for job_id in job_ids:
                db.execute(
                    "DELETE FROM creative.review_decisions WHERE org=%s AND job=%s",
                    (org, job_id),
                )
            db.execute(
                "DELETE FROM creative.jobs WHERE org=%s AND campaign=%s",
                (org, campaign),
            )
            db.execute(
                "DELETE FROM creative.exports WHERE org=%s AND campaign=%s",
                (org, campaign),
            )
            db.execute(
                "DELETE FROM creative.product_references WHERE org=%s AND campaign=%s",
                (org, campaign),
            )
            db.execute(
                "DELETE FROM creative.briefs WHERE org=%s AND campaign=%s",
                (org, campaign),
            )
            db.execute(
                "DELETE FROM creative.campaigns WHERE org=%s AND id=%s",
                (org, campaign),
            )
        store.delete_campaign(org, versions, references)
        return {"deleted": True, "campaign": str(campaign)}

    @app.post(CAMPAIGN + "/briefs", status_code=201)
    def create_brief(org: UUID, campaign: UUID, body: Brief, who=write):
        access(org, who, True)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
            if body.product_reference_ids:
                found = db.execute(
                    """SELECT id FROM creative.product_references
                       WHERE org=%s AND campaign=%s AND id=ANY(%s)""",
                    (org, campaign, body.product_reference_ids),
                ).fetchall()
                if len(found) != len(body.product_reference_ids):
                    raise HTTPException(
                        422, "A product reference is missing from this campaign"
                    )
            row = db.execute(
                "INSERT INTO creative.briefs(org,campaign,id,rules) VALUES (%s,%s,%s,%s) RETURNING id,rules",
                (org, campaign, uuid4(), Jsonb(body.model_dump(mode="json"))),
            ).fetchone()
            issuer, subject = identity(who)
            audit_event(db, org, issuer, subject, "creative.brief.created", {"campaign": str(campaign), "brief": str(row["id"])})
            return row

    @app.post(CAMPAIGN + "/product-references", status_code=201)
    async def upload_product_reference(
        org: UUID,
        campaign: UUID,
        request: Request,
        name: str = Query(min_length=1, max_length=120),
        who=write,
    ):
        access(org, who, True)
        with connect(dsn, org) as db:
            campaign_exists(db, org, campaign)
        if not name.strip():
            raise HTTPException(422, "Product reference name cannot be blank")
        media_type = request.headers.get("content-type", "").split(";")[0]
        signatures = {
            "image/png": b"\x89PNG\r\n\x1a\n",
            "image/jpeg": b"\xff\xd8\xff",
        }
        if media_type not in signatures:
            raise HTTPException(415, "Upload a PNG or JPEG product reference")
        length = int(request.headers["content-length"])
        if not 1 <= length <= MAX_REFERENCE_BYTES:
            raise HTTPException(422, "Product reference must be at most 5 MiB")
        if shutil.disk_usage(store.root).free < max(4 * MAX_REFERENCE_BYTES, length):
            raise HTTPException(503, "Media storage is full")
        reference_id = uuid4()
        path = store.reference_path(org, reference_id, media_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        sha = hashlib.sha256()
        signature = bytearray()
        staged = None
        issuer, subject = identity(who)
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix="reference-", delete=False
            ) as sink:
                staged = Path(sink.name)
                async for block in request.stream():
                    count += len(block)
                    if count > length or count > MAX_REFERENCE_BYTES:
                        raise HTTPException(413, "Product reference exceeds its limit")
                    signature.extend(block[: max(0, len(signatures[media_type]) - len(signature))])
                    sha.update(block)
                    if block:
                        await run_in_threadpool(sink.write, block)
                if count != length or not signature.startswith(signatures[media_type]):
                    raise HTTPException(422, "Invalid or incomplete product reference")
                await run_in_threadpool(sink.flush)
                await run_in_threadpool(os.fsync, sink.fileno())

            def register():
                with connect(dsn, org) as db:
                    db.execute(
                        "SELECT 1 FROM creative.campaigns WHERE org=%s AND id=%s FOR UPDATE",
                        (org, campaign),
                    )
                    total = db.execute(
                        """SELECT count(*) AS count,coalesce(sum(bytes),0) AS bytes
                           FROM creative.product_references WHERE org=%s AND campaign=%s""",
                        (org, campaign),
                    ).fetchone()
                    if total["count"] >= 100 or total["bytes"] + count > 100 * 1024 * 1024:
                        raise HTTPException(413, "Campaign product-reference limit reached")
                    os.replace(native_path(staged), native_path(path))
                    db.execute(
                        """INSERT INTO creative.product_references
                           (org,campaign,id,name,media_type,bytes,sha256)
                           VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                        (
                            org,
                            campaign,
                            reference_id,
                            name.strip(),
                            media_type,
                            count,
                            sha.hexdigest(),
                        ),
                    )
                    audit_event(
                        db,
                        org,
                        issuer,
                        subject,
                        "creative.product_reference.uploaded",
                        {
                            "campaign": str(campaign),
                            "reference": str(reference_id),
                            "sha256": sha.hexdigest(),
                            "bytes": count,
                        },
                    )

            try:
                await run_in_threadpool(register)
            except (psycopg.Error, OSError, HTTPException):
                path.unlink(missing_ok=True)
                raise
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        return {
            "id": reference_id,
            "name": name.strip(),
            "media_type": media_type,
            "bytes": count,
            "sha256": sha.hexdigest(),
        }

    @app.post(CAMPAIGN + "/exports", status_code=201)
    async def upload(
        org: UUID,
        campaign: UUID,
        request: Request,
        label: str = Query(min_length=1, max_length=120),
        revision_of: UUID | None = None,
        who=write,
    ):
        def authorize():
            access(org, who, True)
            with connect(dsn, org) as db:
                campaign_exists(db, org, campaign)
                if (
                    revision_of
                    and not db.execute(
                        "SELECT 1 FROM creative.exports WHERE org=%s AND campaign=%s AND version=%s",
                        (org, campaign, revision_of),
                    ).fetchone()
                ):
                    raise HTTPException(404, "Prior export not found")

        await run_in_threadpool(authorize)
        if request.headers.get("content-type", "").split(";")[0] not in {
            "video/mp4",
            "application/octet-stream",
        }:
            raise HTTPException(415, "Upload an MP4")
        length = int(request.headers["content-length"])
        if length < 12:
            raise HTTPException(422, "Incomplete MP4")
        if shutil.disk_usage(store.root).free < max(4 * MAX_BYTES, length):
            raise HTTPException(503, "Media storage is full")
        version = uuid4()
        path = store.path(org, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        sha = hashlib.sha256()
        signature = bytearray()
        staged = None
        issuer, subject = identity(who)
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix="upload-", delete=False
            ) as sink:
                staged = Path(sink.name)
                async for block in request.stream():
                    count += len(block)
                    if count > length:
                        raise HTTPException(413, "Upload exceeds declared length")
                    signature.extend(block[: max(0, 12 - len(signature))])
                    sha.update(block)
                    if block:
                        await run_in_threadpool(sink.write, block)
                if count != length or signature[4:8] != b"ftyp":
                    raise HTTPException(422, "Incomplete MP4 or invalid container")
                await run_in_threadpool(sink.flush)
                await run_in_threadpool(os.fsync, sink.fileno())

            def register():
                try:
                    with connect(dsn, org) as db:
                        # Serialize registration to keep the campaign's byte quota consistent.
                        db.execute(
                            "SELECT 1 FROM creative.campaigns WHERE org=%s AND id=%s FOR UPDATE",
                            (org, campaign),
                        )
                        storage = db.execute(
                            "SELECT coalesce(sum(bytes),0) AS total FROM creative.exports WHERE org=%s AND campaign=%s",
                            (org, campaign),
                        ).fetchone()["total"]
                        if storage + count > 1024 * 1024 * 1024:
                            raise HTTPException(413, "Campaign storage quota reached")
                        os.replace(native_path(staged), native_path(path))
                        db.execute(
                            """INSERT INTO creative.exports(org,campaign,version,label,revision_of,bytes,sha256)
                                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                            (
                                org,
                                campaign,
                                version,
                                label,
                                revision_of,
                                count,
                                sha.hexdigest(),
                            ),
                        )
                        audit_event(
                            db,
                            org,
                            issuer,
                            subject,
                            "creative.export.uploaded",
                            {
                                "campaign": str(campaign),
                                "version": str(version),
                                "revision_of": str(revision_of) if revision_of else None,
                                "sha256": sha.hexdigest(),
                                "bytes": count,
                                "label": label,
                            },
                        )
                except HTTPException:
                    raise
                except OSError as exc:
                    log.warning(
                        "Could not finalize media (errno=%s, winerror=%s)",
                        exc.errno,
                        getattr(exc, "winerror", None),
                    )
                    raise HTTPException(503, "Media storage unavailable") from exc

            await run_in_threadpool(register)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        return {
            "version": version,
            "bytes": count,
            "sha256": sha.hexdigest(),
            "revision_of": revision_of,
        }

    @app.get(CAMPAIGN + "/exports/{version}/media")
    def media(org: UUID, campaign: UUID, version: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            row = db.execute(
                "SELECT bytes FROM creative.exports WHERE org=%s AND campaign=%s AND version=%s",
                (org, campaign, version),
            ).fetchone()
        path = store.path(org, version)
        if not row or not path.is_file():
            raise HTTPException(404, "Media not found")
        return FileResponse(path, media_type="video/mp4")

    @app.post(CAMPAIGN + "/exports/{version}/evidence-link", status_code=201)
    def evidence_link(org: UUID, campaign: UUID, version: UUID, who=read):
        access(org, who)
        expires = int(time.time()) + 300
        signature = evidence_signature(secret, org, campaign, version, expires)
        issuer, subject = identity(who)
        with connect(dsn, org) as db:
            row = db.execute(
                "SELECT 1 FROM creative.exports WHERE org=%s AND campaign=%s AND version=%s",
                (org, campaign, version),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Export not found")
            audit_event(
                db,
                org,
                issuer,
                subject,
                "creative.evidence_link.issued",
                {"campaign": str(campaign), "version": str(version), "expires": expires},
            )
        return {
            "url": (
                CAMPAIGN.format(org=org, campaign=campaign)
                + f"/exports/{version}/evidence"
                + f"?expires={expires}&signature={signature}"
            ),
            "expires_at": expires,
        }

    @app.get(CAMPAIGN + "/exports/{version}/evidence")
    def evidence(org: UUID, campaign: UUID, version: UUID, expires: int = 0, signature: str = ""):
        if expires <= int(time.time()):
            raise HTTPException(410, "Evidence link expired")
        expected = evidence_signature(secret, org, campaign, version, expires)
        if not hmac.compare_digest(signature, expected):
            raise HTTPException(403, "Invalid evidence link")
        with connect(dsn, org) as db:
            row = db.execute(
                "SELECT 1 FROM creative.exports WHERE org=%s AND campaign=%s AND version=%s",
                (org, campaign, version),
            ).fetchone()
        path = store.path(org, version)
        if not row or not path.is_file():
            raise HTTPException(404, "Evidence not found")
        return FileResponse(path, media_type="video/mp4")

    @app.post(CAMPAIGN + "/jobs", status_code=202)
    def enqueue(org: UUID, campaign: UUID, body: Run, who=write):
        access(org, who, True)
        with connect(dsn, org) as db:
            if not db.execute(
                """
                SELECT 1 FROM creative.exports e JOIN creative.briefs b USING(org,campaign)
                WHERE e.org=%s AND e.campaign=%s AND e.version=%s AND b.id=%s
                """,
                (org, campaign, body.version, body.brief),
            ).fetchone():
                raise HTTPException(404, "Export or brief not found in this campaign")
            db.execute(
                """INSERT INTO creative.jobs(org,campaign,id,version,brief,bundle)
                VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(org,campaign,version,brief,bundle) DO NOTHING
                """,
                (org, campaign, uuid4(), body.version, body.brief, BUNDLE),
            )
            row = db.execute(
                """SELECT id,state FROM creative.jobs WHERE
                org=%s AND campaign=%s AND version=%s AND brief=%s AND bundle=%s
                """,
                (org, campaign, body.version, body.brief, BUNDLE),
            ).fetchone()
            issuer, subject = identity(who)
            audit_event(
                db,
                org,
                issuer,
                subject,
                "creative.job.queued",
                {
                    "campaign": str(campaign),
                    "job": str(row["id"]),
                    "version": str(body.version),
                    "brief": str(body.brief),
                    "bundle": BUNDLE,
                },
            )
            return row

    @app.get(CAMPAIGN + "/jobs/{job}")
    def job_result(org: UUID, campaign: UUID, job: UUID, who=read):
        access(org, who)
        with connect(dsn, org) as db:
            row = db.execute(
                """SELECT j.id,j.state,j.version,j.brief,j.bundle,j.result,j.error_code,e.revision_of,
                    b.rules FROM creative.jobs j JOIN creative.exports e USING(org,campaign,version)
                    JOIN creative.briefs b ON b.org=j.org AND b.campaign=j.campaign AND b.id=j.brief
                    WHERE j.org=%s AND j.campaign=%s AND j.id=%s""",
                (org, campaign, job),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Job not found")
            row["reviews"] = db.execute(
                """SELECT id,decision,note,actor_issuer,actor_subject,created_at
                   FROM creative.review_decisions WHERE org=%s AND job=%s ORDER BY created_at DESC,id LIMIT 50""",
                (org, job),
            ).fetchall()
            if row["result"] and row["revision_of"]:
                before = db.execute(
                    """SELECT result FROM creative.jobs WHERE org=%s AND campaign=%s AND version=%s
                     AND brief=%s AND bundle=%s AND state='complete'""",
                    (org, campaign, row["revision_of"], row["brief"], row["bundle"]),
                ).fetchone()
                if before:
                    row["comparison"] = compare_reports(before["result"], row["result"])
            return row

    @app.post(CAMPAIGN + "/jobs/{job}/reviews", status_code=201)
    def review(org: UUID, campaign: UUID, job: UUID, body: Decision, who=write):
        access(org, who, True)
        with connect(dsn, org) as db:
            row = db.execute(
                "SELECT state,result FROM creative.jobs WHERE org=%s AND campaign=%s AND id=%s",
                (org, campaign, job),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Job not found")
            if row["state"] != "complete":
                raise HTTPException(
                    409, "Wait for a completed analysis before recording a decision"
                )
            if body.decision == "approved" and row["result"]["decision"] == "fail":
                raise HTTPException(
                    409, "Fix the blocking technical checks before approval"
                )
            row = db.execute(
                """INSERT INTO creative.review_decisions
                (org,job,id,actor_issuer,actor_subject,decision,note) VALUES (%s,%s,%s,%s,%s,%s,%s)
                RETURNING id,decision,note,created_at""",
                (org, job, uuid4(), *identity(who), body.decision, body.note),
            ).fetchone()
            issuer, subject = identity(who)
            audit_event(
                db,
                org,
                issuer,
                subject,
                "creative.review.recorded",
                {
                    "campaign": str(campaign),
                    "job": str(job),
                    "decision": body.decision,
                    "note": body.note,
                },
            )
            return row

    return app
