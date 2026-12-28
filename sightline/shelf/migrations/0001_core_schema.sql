CREATE SCHEMA IF NOT EXISTS shelf;

CREATE TABLE shelf.organizations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    slug text NOT NULL UNIQUE
        CHECK (slug ~ '^[a-z0-9][a-z0-9-]{1,62}$'),
    name text NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 200),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE shelf.organization_members (
    organization_id uuid NOT NULL REFERENCES shelf.organizations(id),
    identity_issuer text NOT NULL CHECK (length(trim(identity_issuer)) BETWEEN 1 AND 512),
    identity_subject text NOT NULL CHECK (length(trim(identity_subject)) BETWEEN 1 AND 512),
    role text NOT NULL CHECK (role IN ('owner', 'admin', 'researcher', 'viewer')),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (organization_id, identity_issuer, identity_subject)
);

CREATE TABLE shelf.studies (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL REFERENCES shelf.organizations(id),
    name text NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 200),
    status text NOT NULL DEFAULT 'draft'
        CHECK (status IN ('draft', 'active', 'paused', 'completed', 'archived')),
    quality_policy jsonb NOT NULL
        CHECK (jsonb_typeof(quality_policy) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (organization_id, id)
);

CREATE TABLE shelf.products (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL REFERENCES shelf.organizations(id),
    name text NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 200),
    brand text CHECK (brand IS NULL OR length(brand) <= 200),
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(metadata) = 'object'),
    image_object_key text
        CHECK (image_object_key IS NULL OR image_object_key !~* '^https?://'),
    image_sha256 bytea CHECK (image_sha256 IS NULL OR octet_length(image_sha256) = 32),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (organization_id, id)
);

CREATE TABLE shelf.study_products (
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    product_id uuid NOT NULL,
    position smallint NOT NULL CHECK (position BETWEEN 1 AND 4),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (organization_id, study_id, product_id),
    UNIQUE (organization_id, study_id, position),
    FOREIGN KEY (organization_id, study_id)
        REFERENCES shelf.studies (organization_id, id),
    FOREIGN KEY (organization_id, product_id)
        REFERENCES shelf.products (organization_id, id)
);

CREATE TABLE shelf.participants (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    participant_ref uuid NOT NULL DEFAULT gen_random_uuid(),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (organization_id, study_id, id),
    UNIQUE (organization_id, study_id, participant_ref),
    FOREIGN KEY (organization_id, study_id)
        REFERENCES shelf.studies (organization_id, id)
);

CREATE TABLE shelf.participant_invitations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    participant_id uuid,
    token_digest bytea NOT NULL UNIQUE CHECK (octet_length(token_digest) = 32),
    expires_at timestamptz NOT NULL,
    accepted_at timestamptz,
    revoked_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (accepted_at IS NULL OR accepted_at < expires_at),
    CHECK ((accepted_at IS NULL) = (participant_id IS NULL)),
    CHECK (revoked_at IS NULL OR revoked_at >= created_at),
    FOREIGN KEY (organization_id, study_id, participant_id)
        REFERENCES shelf.participants (organization_id, study_id, id),
    FOREIGN KEY (organization_id, study_id)
        REFERENCES shelf.studies (organization_id, id)
);

CREATE TABLE shelf.consent_records (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    participant_id uuid NOT NULL,
    consent_version text NOT NULL CHECK (length(trim(consent_version)) BETWEEN 1 AND 128),
    adult_confirmed boolean NOT NULL CHECK (adult_confirmed),
    accepted_at timestamptz NOT NULL,
    revoked_at timestamptz,
    UNIQUE (organization_id, study_id, participant_id, id),
    CHECK (revoked_at IS NULL OR revoked_at >= accepted_at),
    FOREIGN KEY (organization_id, study_id, participant_id)
        REFERENCES shelf.participants (organization_id, study_id, id)
);

CREATE TABLE shelf.participant_sessions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    participant_id uuid NOT NULL,
    consent_id uuid NOT NULL,
    status text NOT NULL DEFAULT 'created'
        CHECK (status IN ('created', 'in_progress', 'completed', 'withdrawn', 'expired')),
    started_at timestamptz,
    ended_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (organization_id, study_id, id),
    CHECK (ended_at IS NULL OR (started_at IS NOT NULL AND ended_at >= started_at)),
    FOREIGN KEY (organization_id, study_id, participant_id)
        REFERENCES shelf.participants (organization_id, study_id, id),
    FOREIGN KEY (organization_id, study_id, participant_id, consent_id)
        REFERENCES shelf.consent_records (organization_id, study_id, participant_id, id)
);

CREATE TABLE shelf.product_aois (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    product_id uuid NOT NULL,
    layout_revision text NOT NULL CHECK (length(trim(layout_revision)) BETWEEN 1 AND 128),
    x double precision NOT NULL CHECK (x BETWEEN 0 AND 1 AND x < 'Infinity'::float8),
    y double precision NOT NULL CHECK (y BETWEEN 0 AND 1 AND y < 'Infinity'::float8),
    width double precision NOT NULL CHECK (width > 0 AND width <= 1 AND width < 'Infinity'::float8),
    height double precision NOT NULL CHECK (height > 0 AND height <= 1 AND height < 'Infinity'::float8),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (organization_id, study_id, product_id, layout_revision),
    CHECK (x + width <= 1 AND y + height <= 1),
    FOREIGN KEY (organization_id, study_id, product_id)
        REFERENCES shelf.study_products (organization_id, study_id, product_id)
);

CREATE TABLE shelf.gaze_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    session_id uuid NOT NULL,
    schema_version text NOT NULL CHECK (schema_version = '1.0'),
    sequence bigint NOT NULL CHECK (sequence >= 0),
    capture_time_ms double precision NOT NULL
        CHECK (capture_time_ms >= 0 AND capture_time_ms < 'Infinity'::float8),
    inference_time_ms double precision NOT NULL
        CHECK (inference_time_ms >= 0 AND inference_time_ms < 'Infinity'::float8),
    x double precision CHECK (x BETWEEN 0 AND 1 AND x < 'Infinity'::float8),
    y double precision CHECK (y BETWEEN 0 AND 1 AND y < 'Infinity'::float8),
    tracking_status text NOT NULL CHECK (tracking_status IN ('valid', 'invalid')),
    confidence double precision CHECK (confidence BETWEEN 0 AND 1 AND confidence < 'Infinity'::float8),
    uncertainty_x double precision CHECK (uncertainty_x BETWEEN 0 AND 1 AND uncertainty_x < 'Infinity'::float8),
    uncertainty_y double precision CHECK (uncertainty_y BETWEEN 0 AND 1 AND uncertainty_y < 'Infinity'::float8),
    calibration_id text CHECK (calibration_id IS NULL OR length(calibration_id) BETWEEN 1 AND 128),
    model_version text NOT NULL CHECK (length(model_version) BETWEEN 1 AND 128),
    device_profile text NOT NULL CHECK (device_profile ~ '^[a-z0-9][a-z0-9._-]{0,63}$'),
    invalid_reason text CHECK (invalid_reason IS NULL OR invalid_reason ~ '^[a-z0-9][a-z0-9_]{0,63}$'),
    received_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (session_id, sequence),
    FOREIGN KEY (organization_id, study_id, session_id)
        REFERENCES shelf.participant_sessions (organization_id, study_id, id),
    CHECK (
        (
            tracking_status = 'valid'
            AND x IS NOT NULL AND y IS NOT NULL
            AND confidence IS NOT NULL
            AND uncertainty_x IS NOT NULL AND uncertainty_y IS NOT NULL
            AND calibration_id IS NOT NULL
            AND invalid_reason IS NULL
        )
        OR
        (
            tracking_status = 'invalid'
            AND x IS NULL AND y IS NULL
            AND invalid_reason IS NOT NULL
        )
    )
);

CREATE TABLE shelf.shopping_clicks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_id uuid NOT NULL,
    study_id uuid NOT NULL,
    session_id uuid NOT NULL,
    product_id uuid NOT NULL,
    idempotency_key uuid NOT NULL,
    capture_time_ms double precision NOT NULL
        CHECK (capture_time_ms >= 0 AND capture_time_ms < 'Infinity'::float8),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (session_id, idempotency_key),
    FOREIGN KEY (organization_id, study_id, session_id)
        REFERENCES shelf.participant_sessions (organization_id, study_id, id),
    FOREIGN KEY (organization_id, study_id, product_id)
        REFERENCES shelf.study_products (organization_id, study_id, product_id)
);

CREATE INDEX participant_invitations_study_idx
    ON shelf.participant_invitations (organization_id, study_id, expires_at);
CREATE INDEX participant_sessions_study_idx
    ON shelf.participant_sessions (organization_id, study_id, status, created_at);
CREATE INDEX gaze_events_session_time_idx
    ON shelf.gaze_events (organization_id, study_id, session_id, capture_time_ms);
CREATE INDEX shopping_clicks_study_time_idx
    ON shelf.shopping_clicks (organization_id, study_id, created_at);

CREATE OR REPLACE FUNCTION shelf.current_organization_id()
RETURNS uuid
LANGUAGE sql
STABLE
PARALLEL SAFE
AS $function$
    SELECT NULLIF(current_setting('shelf.organization_id', true), '')::uuid
$function$;

ALTER TABLE shelf.organizations ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.organizations FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.organizations
    USING (id = shelf.current_organization_id())
    WITH CHECK (id = shelf.current_organization_id());

ALTER TABLE shelf.organization_members ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.organization_members FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.organization_members
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.studies ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.studies FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.studies
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.products ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.products FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.products
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.study_products ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.study_products FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.study_products
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.participants ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.participants FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.participants
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.participant_invitations ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.participant_invitations FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.participant_invitations
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.consent_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.consent_records FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.consent_records
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.participant_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.participant_sessions FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.participant_sessions
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.product_aois ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.product_aois FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.product_aois
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.gaze_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.gaze_events FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.gaze_events
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.shopping_clicks ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.shopping_clicks FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.shopping_clicks
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());
