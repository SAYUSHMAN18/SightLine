"""PostgreSQL participant workflow. The invitation is a private, resumable capability."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import logging
import secrets
from statistics import median
from math import hypot, sqrt
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from .analytics import generate_four_product_aois
from .packaging import pack_png

log = logging.getLogger(__name__)


class Invite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: UUID
    redesign: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")


class Consent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    adult_and_consents: StrictBool


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected: UUID
    elapsed_ms: int = Field(ge=0, le=3600000, strict=True)
    recall: str = Field(max_length=120)
    idempotency_key: UUID | None = None


def digest(value):
    return hashlib.sha256(value).hexdigest()


def choose_balanced_arm(counts: dict[str, int], arms: tuple[str, str] = ("original", "redesign")):
    """Choose among least-issued arms, rather than applying unequal allocation."""
    if set(arms) != {"original", "redesign"}:
        raise ValueError("experiment assignment requires original and redesign arms")
    minimum = min(counts.get(arm, 0) for arm in arms)
    candidates = [arm for arm in arms if counts.get(arm, 0) == minimum]
    return secrets.choice(candidates)


def install_fieldwork(app, dsn, principal, require_role):
    @contextmanager
    def database(org):
        if not dsn:
            raise HTTPException(
                503, "Configure and migrate the Shelf PostgreSQL database"
            )
        import psycopg

        try:
            with psycopg.connect(dsn, connect_timeout=4) as conn:
                conn.execute(
                    "SELECT set_config('shelf.organization_id', %s, true)", (str(org),)
                )
                yield conn
        except psycopg.Error as exc:
            sqlstate = exc.sqlstate or "unknown"
            diagnostic = getattr(getattr(exc, "diag", None), "message_primary", None)
            log.warning(
                "Shelf PostgreSQL request failed (sqlstate=%s, diagnostic=%s)",
                sqlstate,
                diagnostic or "unspecified",
            )
            raise HTTPException(503, "Shelf data is unavailable") from exc

    base = "/v2/shelf/organizations/{org}/studies/{study}"
    visit = "/v2/shelf/participate/{org}/{study}"

    def invitation(db, study, token, *, allow_closed=False):
        if not token or len(token) != 43:
            raise HTTPException(403, "Invitation unavailable")
        row = db.execute(
            """
            SELECT i.id,i.shelf_snapshot,s.status FROM shelf.participant_invitations i
            JOIN shelf.studies s ON s.id=i.study_id
            WHERE i.study_id=%s AND i.token_digest=%s AND i.revoked_at IS NULL
              AND i.expires_at>now() FOR UPDATE OF i FOR SHARE OF s
        """,
            (study, hashlib.sha256(token.encode()).digest()),
        ).fetchone()
        if not row or not row[1]:
            raise HTTPException(403, "Invitation unavailable")
        if not allow_closed and row[2] != "active":
            raise HTTPException(409, "Study is closed")
        return row[:2]

    @app.post("/v2/shelf/organizations/{org}/pack-assets", status_code=201)
    async def artwork(
        org: UUID,
        request: Request,
        width: int = Query(ge=1, le=640),
        height: int = Query(ge=1, le=640),
        who=Depends(principal("shelf:write")),
    ):
        require_role(str(org), who, writable=True)
        pixels = bytearray()
        async for block in request.stream():
            if len(pixels) + len(block) > width * height * 3:
                raise HTTPException(413, "Artwork exceeds declared dimensions")
            pixels.extend(block)
        try:
            png = pack_png(width, height, bytes(pixels))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        key = digest(png)
        from starlette.concurrency import run_in_threadpool

        def save():
            with database(org) as db:
                db.execute(
                    "INSERT INTO shelf.pack_assets VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                    (key, org, png),
                )

        await run_in_threadpool(save)
        return {"image_object_key": "packs/" + key, "image_sha256": key}

    @app.post(base + "/invitations", status_code=201)
    def invite(
        org: UUID, study: UUID, body: Invite, who=Depends(principal("shelf:write"))
    ):
        require_role(str(org), who, writable=True)
        with database(org) as db:
            rows = db.execute(
                """
                SELECT s.name,p.id::text,p.name,p.brand,a.digest FROM shelf.studies s
                JOIN shelf.study_products sp ON s.id=sp.study_id JOIN shelf.products p ON p.id=sp.product_id
                JOIN shelf.pack_assets a ON a.organization_id=p.organization_id
                  AND p.image_object_key='packs/'||a.digest AND p.image_sha256=decode(a.digest,'hex')
                WHERE s.id=%s AND s.status='active' ORDER BY sp.position FOR SHARE OF s,p,sp
            """,
                (study,),
            ).fetchall()
            products = [dict(id=r[1], name=r[2], brand=r[3], asset=r[4]) for r in rows]
            if len(products) != 4 or str(body.target) not in {
                p["id"] for p in products
            }:
                raise HTTPException(
                    409,
                    "An active four-product study with saved artwork and a valid target is required",
                )
            snapshot = dict(
                title=rows[0][0], products=products, target=str(body.target)
            )
            experiment = digest(
                json.dumps([snapshot, body.redesign], sort_keys=True).encode()
            )
            arm = "original"
            if body.redesign:
                target = next(p for p in products if p["id"] == str(body.target))
                if (
                    body.redesign == target["asset"]
                    or not db.execute(
                        "SELECT 1 FROM shelf.pack_assets WHERE digest=%s",
                        (body.redesign,),
                    ).fetchone()
                ):
                    raise HTTPException(
                        422, "Choose distinct uploaded redesign artwork"
                    )
                # Serialize allocation for this study. Count issued invites, including dropouts.
                db.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                    (experiment,),
                )
                counts = dict(
                    db.execute(
                        """SELECT shelf_snapshot->>'arm', count(*)
                    FROM shelf.participant_invitations WHERE study_id=%s
                    AND shelf_snapshot->>'experiment'=%s GROUP BY 1""",
                        (study, experiment),
                    ).fetchall()
                )
                arms = ("original", "redesign")
                arm = choose_balanced_arm(counts, arms)
                if arm == "redesign":
                    target["asset"] = body.redesign
            snapshot.update(experiment=experiment, arm=arm)
            secrets.SystemRandom().shuffle(products)
            snapshot["products"] = products
            revision = digest(json.dumps(snapshot, sort_keys=True).encode())
            ordered_ids = [product["id"] for product in products]
            layout_revision = revision
            for aoi in generate_four_product_aois(
                layout_revision,
                ordered_ids,
            ):
                db.execute(
                    """
                    INSERT INTO shelf.product_aois (
                        organization_id, study_id, product_id, layout_revision,
                        x, y, width, height
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (
                        organization_id, study_id, product_id, layout_revision
                    ) DO UPDATE SET
                        x = EXCLUDED.x,
                        y = EXCLUDED.y,
                        width = EXCLUDED.width,
                        height = EXCLUDED.height
                    """,
                    (
                        org,
                        study,
                        aoi.product_id,
                        layout_revision,
                        aoi.x,
                        aoi.y,
                        aoi.width,
                        aoi.height,
                    ),
                )
            token = secrets.token_urlsafe(32)
            db.execute(
                """INSERT INTO shelf.participant_invitations
                (organization_id,study_id,token_digest,expires_at,shelf_snapshot,revision)
                VALUES (%s,%s,%s,now()+interval '7 days',%s,%s)""",
                (
                    org,
                    study,
                    hashlib.sha256(token.encode()).digest(),
                    json.dumps(snapshot),
                    revision,
                ),
            )
        return {
            "link": f"/shelf/participant#{org}/{study}/{token}",
            "revision": revision,
        }

    @app.post(visit + "/consent")
    def consent(
        org: UUID, study: UUID, body: Consent, x_invitation: str = Header(max_length=64)
    ):
        if not body.adult_and_consents:
            raise HTTPException(422, "Adult study consent required")
        with database(org) as db:
            key, snapshot = invitation(db, study, x_invitation)
            session = db.execute(
                "SELECT status FROM shelf.participant_sessions WHERE invitation_id=%s",
                (key,),
            ).fetchone()
            if session:
                if session[0] != "in_progress":
                    raise HTTPException(409, "Study already submitted")
                return {k: snapshot[k] for k in ("title", "target", "products")}
            participant = db.execute(
                "INSERT INTO shelf.participants (organization_id,study_id) VALUES (%s,%s) RETURNING id",
                (org, study),
            ).fetchone()[0]
            receipt = db.execute(
                """INSERT INTO shelf.consent_records
                (organization_id,study_id,participant_id,consent_version,adult_confirmed,accepted_at)
                VALUES (%s,%s,%s,'shelf-behavior-1',true,now()) RETURNING id""",
                (org, study, participant),
            ).fetchone()[0]
            db.execute(
                """INSERT INTO shelf.participant_sessions
                (organization_id,study_id,participant_id,consent_id,invitation_id,status,started_at)
                VALUES (%s,%s,%s,%s,%s,'in_progress',now())""",
                (org, study, participant, receipt, key),
            )
            db.execute(
                "UPDATE shelf.participant_invitations SET participant_id=%s, accepted_at=now() WHERE id=%s",
                (participant, key),
            )
            return {k: snapshot[k] for k in ("title", "target", "products")}

    @app.get(visit + "/artwork/{asset}")
    def image(
        org: UUID, study: UUID, asset: str, x_invitation: str = Header(max_length=64)
    ):
        with database(org) as db:
            key, snapshot = invitation(db, study, x_invitation)
            if asset not in {p["asset"] for p in snapshot["products"]}:
                raise HTTPException(404, "Unknown artwork")
            row = db.execute(
                """SELECT a.png FROM shelf.pack_assets a WHERE a.digest=%s
                AND EXISTS (SELECT 1 FROM shelf.participant_sessions WHERE invitation_id=%s AND status='in_progress')""",
                (asset, key),
            ).fetchone()
            if not row:
                raise HTTPException(403, "Consent required")
            return Response(
                bytes(row[0]),
                media_type="image/png",
                headers={"Cache-Control": "no-store"},
            )

    @app.post(visit + "/complete")
    def complete(
        org: UUID, study: UUID, body: Answer, x_invitation: str = Header(max_length=64)
    ):
        with database(org) as db:
            key, snapshot = invitation(db, study, x_invitation)
            if str(body.selected) not in {p["id"] for p in snapshot["products"]}:
                raise HTTPException(422, "Choose an assigned product")
            row = db.execute(
                """UPDATE shelf.participant_sessions SET selection=%s,elapsed_ms=%s,recalled_brand=%s,
                status='completed',ended_at=COALESCE(ended_at,now()) WHERE invitation_id=%s AND
                (status='in_progress' OR (status='completed' AND selection=%s AND elapsed_ms=%s AND recalled_brand=%s))
                RETURNING id""",
                (
                    body.selected,
                    body.elapsed_ms,
                    body.recall,
                    key,
                    body.selected,
                    body.elapsed_ms,
                    body.recall,
                ),
            ).fetchone()
            if not row:
                raise HTTPException(
                    409, "Consent required or response already submitted"
                )
            idempotency_key = body.idempotency_key or key
            db.execute(
                """
                INSERT INTO shelf.shopping_clicks (
                    organization_id, study_id, session_id, product_id,
                    idempotency_key, capture_time_ms
                ) SELECT %s,%s,%s,%s,%s,%s
                WHERE NOT EXISTS (SELECT 1 FROM shelf.shopping_clicks WHERE session_id=%s)
                ON CONFLICT (session_id, idempotency_key) DO NOTHING
                """,
                (
                    org,
                    study,
                    row[0],
                    body.selected,
                    idempotency_key,
                    body.elapsed_ms,
                    row[0],
                ),
            )
            return {"submitted": True}

    @app.delete(visit)
    def withdraw(org: UUID, study: UUID, x_invitation: str = Header(max_length=64)):
        with database(org) as db:
            key, _ = invitation(db, study, x_invitation, allow_closed=True)
            db.execute(
                """UPDATE shelf.consent_records SET revoked_at=now() WHERE id IN
                (SELECT consent_id FROM shelf.participant_sessions WHERE invitation_id=%s)""",
                (key,),
            )
            db.execute(
                """UPDATE shelf.participant_sessions SET selection=NULL,elapsed_ms=NULL,recalled_brand=NULL,
                status='withdrawn',ended_at=now() WHERE invitation_id=%s""",
                (key,),
            )
            db.execute(
                "UPDATE shelf.participant_invitations SET revoked_at=now() WHERE id=%s",
                (key,),
            )
        return {"withdrawn": True}

    @app.get(base + "/behavior-report")
    def report(org: UUID, study: UUID, who=Depends(principal("shelf:read"))):
        require_role(str(org), who, writable=False)
        with database(org) as db:
            if not db.execute(
                "SELECT 1 FROM shelf.studies WHERE id=%s", (study,)
            ).fetchone():
                raise HTTPException(404, "Unknown study")
            rows = db.execute(
                """SELECT i.revision,i.shelf_snapshot,s.selection::text,s.elapsed_ms,s.recalled_brand
                FROM shelf.participant_sessions s JOIN shelf.participant_invitations i ON i.id=s.invitation_id
                WHERE s.study_id=%s AND s.status='completed' ORDER BY i.revision,s.id""",
                (study,),
            ).fetchall()
            counts = db.execute(
                """SELECT i.revision,i.shelf_snapshot->>'arm',count(*),count(s.id),
                count(*) FILTER (WHERE s.status='completed'),count(*) FILTER (WHERE i.revoked_at IS NOT NULL)
                FROM shelf.participant_invitations i LEFT JOIN shelf.participant_sessions s ON s.invitation_id=i.id
                WHERE i.study_id=%s AND i.revision IS NOT NULL GROUP BY 1,2 ORDER BY 1""",
                (study,),
            ).fetchall()
        report_data = summarize(rows)
        report_data["participation"] = [
            dict(revision=r, arm=a, issued=i, consented=c, completed=n, withdrawn=w)
            for r, a, i, c, n, w in counts
        ]
        return report_data


def summarize(rows):
    from itertools import groupby

    revisions = []
    for revision, group in groupby(rows, key=lambda r: r[0]):
        entries = list(group)
        snapshot = entries[0][1]
        target = snapshot["target"]
        selected = Counter(row[2] for row in entries)
        brand = next(p["brand"] for p in snapshot["products"] if p["id"] == target)
        correct_times = [r[3] for r in entries if r[2] == target]
        revisions.append(
            dict(
                revision=revision,
                experiment=snapshot.get("experiment"),
                arm=snapshot.get("arm", "original"),
                target=target,
                products=sorted(snapshot["products"], key=lambda p: p["id"]),
                completed=len(entries),
                correct_selections=selected[target],
                selection_counts=dict(selected),
                median_correct_search_ms=median(correct_times)
                if correct_times
                else None,
                exact_target_brand_recall=sum(
                    r[4].strip().casefold() == brand.strip().casefold() for r in entries
                )
                if brand
                else None,
            )
        )
    comparisons = []
    for experiment in sorted({r["experiment"] for r in revisions if r["experiment"]}):
        arms = {}
        for layout in revisions:
            if layout["experiment"] == experiment:
                totals = arms.setdefault(layout["arm"], Counter())
                totals.update({k: layout[k] for k in ("completed", "correct_selections")})
        if set(arms) != {"redesign", "original"}:
            continue

        def interval(arm):
            n = arm["completed"]
            p = arm["correct_selections"] / n
            z = 1.95996398454
            center = (p + z * z / (2 * n)) / (1 + z * z / n)
            width = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            return p, max(0.0, center - width), min(1.0, center + width)

        new, lo_new, hi_new = interval(arms["redesign"])
        old, lo_old, hi_old = interval(arms["original"])
        delta = new - old
        comparisons.append(
            dict(
                experiment=experiment,
                completed_by_arm={name: counts["completed"] for name, counts in arms.items()},
                correct_selection_difference=delta,
                newcombe_95=[
                    delta - hypot(new - lo_new, hi_old - old),
                    delta + hypot(hi_new - new, old - lo_old),
                ],
            )
        )
    return {
        "schema_version": "1.0",
        "method": "behavioral_findability",
        "revisions": revisions,
        "comparisons": comparisons,
    }
