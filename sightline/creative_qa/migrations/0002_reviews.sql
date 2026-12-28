CREATE TABLE creative.review_decisions (
    org uuid NOT NULL, job uuid NOT NULL, id uuid NOT NULL,
    actor_issuer text NOT NULL, actor_subject text NOT NULL,
    decision text NOT NULL CHECK (decision IN ('approved','changes_requested')),
    note text NOT NULL CHECK (length(note)<=1000),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org,job,id),
    FOREIGN KEY (org,job) REFERENCES creative.jobs(org,id)
);
CREATE INDEX creative_review_latest_idx ON creative.review_decisions (org,job,created_at DESC);
ALTER TABLE creative.review_decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE creative.review_decisions FORCE ROW LEVEL SECURITY;
CREATE POLICY organization_scope ON creative.review_decisions
    USING (org=shelf.current_organization_id()) WITH CHECK (org=shelf.current_organization_id());
