# Run SightLine Shelf

The behavioral pilot compares original packaging with a redesign in a randomized four-product search task. Each private invitation freezes its package images, product names, target and positions. A participant consents, finds a product and answers an optional brand recall question. This workflow runs on CPU in the participant browser and in the API. The researcher can print the report or save it to PDF using the browser.

## Start locally

On this Windows installation, double-click **Start SightLine Shelf.cmd**, keep the terminal open, and open [Shelf studio](http://127.0.0.1:8012/shelf). When no database URL is set, the launcher uses the installed PostgreSQL binaries, creates its own persistent cluster under the current user's local application data, applies migrations and starts a loopback-only service. It protects database credentials with Windows DPAPI and stops PostgreSQL when the service exits normally. Set `SHELF_PILOT_HOME` to choose a separate data directory and `SHELF_PILOT_DB_PORT` to override port 35478. Start at step 5 below. To use a separately managed database, follow all steps.

1. Install Python 3.12 and a supported PostgreSQL server. From the SightLine directory run `.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-shelf-db.txt`.
2. Choose a dedicated Shelf database. Set `SHELF_DATABASE_URL` to the migration role's connection string in your shell. Run `.venv\Scripts\python.exe -m scripts.migrate_shelf`. Use this role only for migrations.
3. Provision a separate login role for the application. The following example assumes an existing restricted role named `shelf_app`. Execute the grants as the schema owner after applying migrations. Supply passwords through your database administrator or secret manager.

```sql
GRANT USAGE ON SCHEMA shelf TO shelf_app;
GRANT SELECT ON shelf.schema_migrations TO shelf_app;
GRANT SELECT, INSERT, UPDATE ON shelf.organizations, shelf.customer_accounts,
  shelf.studies, shelf.products, shelf.pack_assets, shelf.participants,
  shelf.participant_invitations, shelf.consent_records, shelf.participant_sessions,
  shelf.product_aois TO shelf_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON shelf.organization_members, shelf.study_products TO shelf_app;
GRANT SELECT (session_id, idempotency_key), INSERT ON shelf.shopping_clicks TO shelf_app;
```

4. Change `SHELF_DATABASE_URL` to the application role. Use a non-owner account without superuser or BYPASSRLS privileges. Run `python -m scripts.check_shelf_database` to verify the role, migration checksums, and tenant RLS policies before starting **Start SightLine Shelf.cmd** or `python -m scripts.serve_shelf`. The launcher also checks the migrations and role. Defaults are loopback and port 8012. The development server displays a short-lived local operator token.
5. Open [Shelf studio](http://127.0.0.1:8012/shelf), enter the token, and create or select a workspace. Upload artwork and enter product names and brands. The first pack is the item to find. Publish, then save the study and target IDs for later sessions.
6. To compare designs, choose the same alternate artwork each time you issue an invitation. Each pair of invitations for that exact comparison contains one original and one redesign, in random order. Each invitation randomizes shelf positions. Share each link privately with one adult participant. A loopback URL only works on the same computer. A remote study requires an authenticated production service on its own HTTPS origin.
7. Refresh the report to see correct selections, per-product selections, median successful search time and exact brand recall. The comparison uses independent-proportion Newcombe intervals based on Wilson limits. Interpret differences as exploratory. The denominator includes completed, unwithdrawn participants. Attrition, repeated participation and selection bias need independent review. A participant can reopen their private link to withdraw during its seven-day lifetime. Agree on a separate post-expiry deletion and retention process before external collection.

## Participant-data retention

SightLine does not choose a participant-data retention period. Obtain and
document the approved period and any legal holds before external collection.
The following command previews deletion for one organization and cutoff;
without `--apply`, it makes no participant-data changes. It excludes sessions
still in progress and reports counts only.

Set `SHELF_RETENTION_DATABASE_URL` to a dedicated PostgreSQL maintenance role
with `SELECT` and `DELETE` on participant, invitation, consent, session, gaze
event, and shopping-click tables. Do not grant `BYPASSRLS`; the command scopes
each transaction to the supplied organization. Set `SIGHTLINE_AUDIT` to the
durable audit-log path before applying a purge. Supply both values from an
operator secret store, not on a command line or in this document.

```powershell
$organizationId = Read-Host "Organization UUID"
$approvedCutoff = Read-Host "Approved cutoff (ISO-8601 timestamp with timezone)"
python -m scripts.purge_shelf_retention `
  --organization-id $organizationId `
  --before $approvedCutoff
python -m scripts.purge_shelf_retention `
  --organization-id $organizationId `
  --before $approvedCutoff `
  --apply
```

Review the dry-run counts and cutoff against the approved policy before
applying. The purge removes eligible participant sessions and their gaze and
click rows, expired invitations, unreferenced consent records, and unreferenced
participant rows in one database transaction. It does not delete study
catalog data or prune the separate audit log. Applied purges write requested
and completed events to the audit chain. Schedule this command only through
an approved operator process; no automatic schedule or retention period is
configured by default. Do not collect external participant data until the
policy, audit backup, and recovery process are agreed.

Images are converted on the researcher device to RGB at a maximum of 512 pixels per side and saved privately as metadata-free PNGs in PostgreSQL. The participant receives the assigned shelf images after consent. Browser timing starts after all images decode. Keep the study tab visible. The portal labels the simulated search and recall results separately from eye tracking.

## Gaze evaluation

The studio links to a local browser experiment using two manually selected eye crops and a CPU ridge regressor. It fits nine targets, checks five unused targets, and displays a preview after validation. Camera disconnect, stop, page hide and resize end the session. It assumes a stationary head. Use its error display to investigate device compatibility. The behavioral reports consume participant choices only.

The browser runtime is fail closed. Configure
`SIGHTLINE_BROWSER_RUNTIME_MANIFEST` only with a verified JSON manifest for an
audited browser/WASM runtime. The local lab reports the runtime status and
does not claim `available` until the manifest is audit-cleared and the WASM
asset checksum matches.

For supervised native evaluation, `sightline.shelf.native.NativeShelfTracker` uses the existing Intel CPU engine with an explicit held-out calibration and a caller-provided layout tolerance. Its confidence describes the observed calibration hit fraction. The uncertainty values are the worst observed per-axis errors on those targets. A larger independent sample is required to interpret either measure for future frames.

## Verification

The A/B difference and its interval pool every completed participant in each arm across randomized shelf layouts. Per-layout summaries remain available. Replaying a completed response, including with a different request key, records a single shopping click.

The CPU integration suite exercises sixteen concurrent-study participants with eight client workers, repeated submissions, and balanced arm assignment. The recovery test runs against a populated disposable database when `SHELF_RECOVERY_TEST=1`, `SHELF_DATABASE_ADMIN_DSN` and `SHELF_TEST_DSN` are set. It dumps the Shelf schema, restores it into a newly created database, compares every table's contents, checks migration and tenant policies under the application role, then removes that temporary database. Use an idle test source containing synthetic participants. This rehearsal covers the logical database. The production audit log, roles, secrets, off-site copies and point-in-time recovery need their own restore procedure.

Run `node tests/shelf_model.cjs` and `python -m pytest tests -k shelf`. For PostgreSQL integration set `SHELF_TEST_DSN` to a migrated disposable database using a restricted runtime account. For the real browser path also set `SHELF_BROWSER_TEST=1` and install Playwright with Chromium, or set `TEST_CHROMIUM` to a local Chrome executable. The test creates fresh organizations and opens the application with GPU acceleration disabled. Use a disposable database because test rows persist.

The Windows pilot path has been live-tested on PostgreSQL 18 with a private
loopback database and a Chrome browser. It passed package publication,
private invitation, adult consent, participant choice/recall, report,
withdrawal and local gaze-calibration UI checks. It does not establish
real-participant accuracy or browser gaze-model clearance.

Release still requires independent webcam and layout validation, recruitment and consent review, retention automation, operational monitoring, recovery exercises and capacity measurements. The local tests do not establish production availability or gaze accuracy across people. Customer identity integration, repeatable billing, and managed recruitment remain separate work.
