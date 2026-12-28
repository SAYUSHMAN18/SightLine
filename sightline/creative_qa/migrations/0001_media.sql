CREATE TABLE creative.campaigns (
    org uuid NOT NULL REFERENCES shelf.organizations(id),
    id uuid NOT NULL, name text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org,id)
);
CREATE TABLE creative.briefs (
    org uuid NOT NULL, campaign uuid NOT NULL, id uuid NOT NULL,
    rules jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org,campaign,id), FOREIGN KEY (org,campaign) REFERENCES creative.campaigns(org,id)
);
CREATE TABLE creative.exports (
    org uuid NOT NULL, campaign uuid NOT NULL, version uuid NOT NULL, label text NOT NULL,
    revision_of uuid, bytes bigint NOT NULL CHECK (bytes BETWEEN 12 AND 52428800),
    sha256 text NOT NULL CHECK (sha256 ~ '^[a-f0-9]{64}$'),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org,campaign,version),
    FOREIGN KEY (org,campaign) REFERENCES creative.campaigns(org,id),
    FOREIGN KEY (org,campaign,revision_of) REFERENCES creative.exports(org,campaign,version)
);
CREATE TABLE creative.jobs (
    org uuid NOT NULL, campaign uuid NOT NULL, id uuid NOT NULL,
    version uuid NOT NULL, brief uuid NOT NULL, bundle text NOT NULL,
    state text NOT NULL DEFAULT 'queued' CHECK (state IN ('queued','running','complete','error')),
    attempts integer NOT NULL DEFAULT 0,
    lease uuid, lease_until timestamptz,
    result jsonb, error_code text,
    created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org,id), UNIQUE (org,campaign,version,brief,bundle),
    FOREIGN KEY (org,campaign,version) REFERENCES creative.exports(org,campaign,version),
    FOREIGN KEY (org,campaign,brief) REFERENCES creative.briefs(org,campaign,id),
    CHECK ((state='running') = (lease IS NOT NULL AND lease_until IS NOT NULL)),
    CHECK ((state='complete') = (result IS NOT NULL))
);
CREATE INDEX creative_job_queue ON creative.jobs (state,created_at);
DO $migration$
DECLARE table_name text;
BEGIN
    FOREACH table_name IN ARRAY ARRAY['campaigns','briefs','exports','jobs']
    LOOP
        EXECUTE format('ALTER TABLE creative.%I ENABLE ROW LEVEL SECURITY', table_name);
        EXECUTE format('ALTER TABLE creative.%I FORCE ROW LEVEL SECURITY', table_name);
        EXECUTE format(
          'CREATE POLICY organization_scope ON creative.%I USING (org=shelf.current_organization_id()) WITH CHECK (org=shelf.current_organization_id())',
          table_name);
    END LOOP;
END;
$migration$;
CREATE POLICY claim_jobs ON creative.jobs
    USING (current_user = 'creative_qa_worker') WITH CHECK (current_user = 'creative_qa_worker');
