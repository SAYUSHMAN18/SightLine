CREATE TABLE shelf.pack_assets (
    digest text NOT NULL,
    organization_id uuid NOT NULL REFERENCES shelf.organizations(id),
    png bytea NOT NULL CHECK (octet_length(png) BETWEEN 1 AND 1500000),
    PRIMARY KEY (organization_id, digest)
);
ALTER TABLE shelf.pack_assets ENABLE ROW LEVEL SECURITY;
ALTER TABLE shelf.pack_assets FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON shelf.pack_assets
    USING (organization_id = shelf.current_organization_id())
    WITH CHECK (organization_id = shelf.current_organization_id());

ALTER TABLE shelf.participant_invitations ADD COLUMN shelf_snapshot jsonb;
ALTER TABLE shelf.participant_invitations ADD COLUMN revision text;
ALTER TABLE shelf.participant_sessions ADD COLUMN invitation_id uuid UNIQUE REFERENCES shelf.participant_invitations(id);
ALTER TABLE shelf.participant_sessions ADD COLUMN selection uuid;
ALTER TABLE shelf.participant_sessions ADD COLUMN elapsed_ms integer CHECK (elapsed_ms BETWEEN 0 AND 3600000);
ALTER TABLE shelf.participant_sessions ADD COLUMN recalled_brand text CHECK (length(recalled_brand) <= 120);
