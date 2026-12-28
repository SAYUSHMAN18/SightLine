CREATE TABLE creative.audit_events (
    org uuid NOT NULL,
    id uuid NOT NULL,
    actor_issuer text NOT NULL,
    actor_subject text NOT NULL,
    action text NOT NULL CHECK (length(action) BETWEEN 1 AND 120),
    details jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org,id),
    FOREIGN KEY (org) REFERENCES shelf.organizations(id)
);
CREATE INDEX creative_audit_latest_idx ON creative.audit_events(org,created_at DESC);
ALTER TABLE creative.audit_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE creative.audit_events FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON creative.audit_events
    USING (org=shelf.current_organization_id())
    WITH CHECK (org=shelf.current_organization_id());
