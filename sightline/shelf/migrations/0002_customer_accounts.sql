CREATE TABLE shelf.customer_accounts (
    identity_issuer text NOT NULL CHECK (length(trim(identity_issuer)) BETWEEN 1 AND 512),
    identity_subject text NOT NULL CHECK (length(trim(identity_subject)) BETWEEN 1 AND 512),
    display_name text CHECK (display_name IS NULL OR length(display_name) <= 200),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (identity_issuer, identity_subject)
);

ALTER TABLE shelf.organization_members
    ADD CONSTRAINT organization_members_account_fk
    FOREIGN KEY (identity_issuer, identity_subject)
    REFERENCES shelf.customer_accounts(identity_issuer, identity_subject);
