# SightLine Shelf

SightLine Shelf is being added as a separate CPU-first release profile. The existing SightLine operator console and its release requirements are unchanged.

For the current four-product pilot, setup, participant workflow, browser research preview and release limits, see [Shelf fieldwork](SHELF_FIELDWORK.md). The sections below describe the original foundation milestone.

## Foundation milestone

The current Shelf foundation contains:

- A Shelf CPU release profile and a separate dependency manifest for the stateless core.
- A versioned `1.0` gaze event contract with a generated JSON Schema.
- An async, runtime-neutral tracker protocol that keeps frame types local and
  rejects events whose sequence, capture time, or calibration does not match
  the submitted frame context.
- A policy-driven scheduler that adapts frame pacing to measured inference
  duration, enforces configured rate bounds, and prevents concurrent inference.
- Governed benchmark manifest/checksum validation and a fail-closed
  browser/WASM runtime status gate.
- A PostgreSQL core schema with tenant row-level security and an ordered,
  checksum-verified migration runner.
- Organization and customer-account APIs with owner, admin, researcher, and
  viewer membership roles.
- Tenant-scoped study and product catalog APIs with frozen quality policies and
  validated study-product placement.
- The Shelf renderer and participant UI for four-package findability layouts,
  private invitations, adult consent, choice/recall collection, and withdrawal.
- Automatic non-overlapping 2×2 product AOIs for each randomized layout
  revision, idempotent shopping-click collection, balanced experiment arms,
  and comparative behavioral reports.
- Explicit per-study confidence, uncertainty, sample-gap, and qualifying-visit thresholds.
- A conservative AOI dwell calculation that counts only adjacent, usable samples in the same product area.

The Shelf profile is intentionally marked `production_ready: false`. The four-product fieldwork workflow, PostgreSQL pilot, tenant APIs and reporting are implemented and locally tested. Real accuracy, independent benchmark coverage and a cleared browser/WASM gaze runtime remain release blockers. The existing OpenVINO webcam models do not constitute a browser/WASM model, and raw camera frames must not be sent to a Shelf service.

Benchmark/runtime manifests now validate SPDX expressions and asset hashes.
Their consent and review fields are still declarations, not independent proof
of rights or approval; signed evidence and a real governed dataset remain
required before release.

## Measurement contract

`GazeEvent.model_json_schema()` is the language-neutral JSON Schema for `schema_version: "1.0"`. Coordinates are normalized to the rendered study area. Capture time is session-relative milliseconds; sequence and capture time must both increase strictly within a measurement stream.

The Python-facing `GazeTracker` protocol defines an asynchronous lifecycle with a runtime-local frame type. A future browser adapter must mirror that lifecycle and emit the same language-neutral `GazeEvent` schema; the shared frame context carries sequence, session-relative capture time, and calibration identity. Initialization, per-frame processing, and close are asynchronous so browser workers and native adapters can follow the same boundary without uploading camera frames. The current OpenVINO webcam path is not wired to this contract because it does not produce calibrated Shelf-area coordinates.

## Inference scheduling

`AdaptiveInferenceScheduler` requires an explicit versioned policy with maximum
and minimum rates, target utilization, and smoothing factor. It updates its
inference-duration estimate from measured adapter wall time, clamps the next
interval to the configured rate bounds, and permits only one active inference.
`process_scheduled_frame` returns no event for a paced-out frame and releases
its reservation if processing fails. Configure the minimum rate together with
the study's maximum sample gap; missed frames are not synthesized or used to
fill long gaps. The repository has no validated device-specific default policy
or real CPU benchmark for these values.

A valid event requires coordinates, confidence, horizontal and vertical uncertainty, and a calibration identifier. An invalid event must omit coordinates and include an explicit `invalid_reason`; available confidence/uncertainty diagnostics may be retained. Unknown fields and non-finite numbers are rejected.

## Quality and dwell

Studies must provide a versioned `GazeQualityPolicy`; no accuracy thresholds are silently selected by the code. Events below that study's confidence threshold or above its uncertainty bounds are classified as low quality. Invalid events are rejected.

Dwell is accumulated only between adjacent usable samples that fall in the same non-overlapping AOI and whose gap is within the study policy. Invalid, low-quality, out-of-AOI, reordered, duplicate, and overlong-gap measurements cannot bridge missing time. The policy's minimum visit duration controls visibility and revisit qualification; all otherwise usable AOI intervals remain represented in total dwell.

These calculations do not establish validated eye-tracking accuracy, statistical significance, or commercial study readiness. Those require independent participant/device validation and a complete data-collection/reporting workflow.

## Organizations and customer accounts

Shelf exposes organization creation/list/detail routes and organization-member
management routes under `/v2/shelf/organizations`. They use JWT subjects plus
an `identity_issuer` claim and support `owner`, `admin`, `researcher`, and
`viewer` roles. A global `admin` scope can administer organizations; ordinary
users must belong to the target organization.

Development uses a dedicated SQLite account store. Set `SHELF_DATABASE_URL`
to use the PostgreSQL account store and add `SIGHTLINE_SHELF_ACCOUNTS_STATE`
to select a separate SQLite fallback path. Production without
`SHELF_DATABASE_URL` fails closed for organization mutations and account data.
The PostgreSQL account migration and service integration have passed the
disposable Windows pilot tests. Production grants, identity-provider
integration and managed deployment still require separate validation.

## PostgreSQL foundation

The versioned SQL migrations target PostgreSQL 13+ and live in
`sightline/shelf/migrations/`. The initial
schema includes organizations and memberships, studies/products, pseudonymous
participants and hashed invitations, adult-confirmed consent, participant
sessions, product AOIs, versioned gaze events, and idempotent shopping clicks.
Tenant-owned tables enable and force row-level security using the transaction
setting `shelf.organization_id`. The service must authenticate and verify
membership before setting that value, and must connect with a non-owner role;
RLS is defense in depth, not a substitute for application authorization.

Set `SHELF_DATABASE_URL` in `.env` or the process environment, install
`requirements-shelf-db.txt`, then run
`python -m scripts.migrate_shelf`. The CLI takes a PostgreSQL advisory lock,
applies pending migrations transactionally, records SHA-256 checksums, and
refuses edits to already-applied migrations. It never prints the connection
string. This adds a live-testable schema/migration foundation; the disposable
Windows pilot has passed fieldwork and Chrome browser integration. Production
grants, backups, deployment, capacity and live PostgreSQL operations remain
outstanding. No raw camera frames or public image URLs are
stored in this schema.

A private Windows PostgreSQL 18 pilot has passed live fieldwork and Chrome
browser integration tests. It does not establish production backup, capacity,
multi-region availability or real-participant accuracy.
