CREATE TABLE creative.product_references (
    org uuid NOT NULL, campaign uuid NOT NULL, id uuid NOT NULL,
    name text NOT NULL CHECK (length(name) BETWEEN 1 AND 120),
    media_type text NOT NULL CHECK (media_type IN ('image/png','image/jpeg')),
    bytes bigint NOT NULL CHECK (bytes BETWEEN 1 AND 5242880),
    sha256 text NOT NULL CHECK (sha256 ~ '^[a-f0-9]{64}$'),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org,campaign,id),
    FOREIGN KEY (org,campaign) REFERENCES creative.campaigns(org,id)
);
ALTER TABLE creative.product_references ENABLE ROW LEVEL SECURITY;
ALTER TABLE creative.product_references FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON creative.product_references
    USING (org=shelf.current_organization_id())
    WITH CHECK (org=shelf.current_organization_id());
