CREATE POLICY member_directory_read ON shelf.organization_members FOR SELECT USING (
    identity_issuer = NULLIF(current_setting('shelf.issuer',true),'') AND
    identity_subject = NULLIF(current_setting('shelf.subject',true),'')
);
CREATE POLICY organization_directory_read ON shelf.organizations FOR SELECT USING (
    current_setting('shelf.directory_admin',true)='on' OR EXISTS (
        SELECT 1 FROM shelf.organization_members m WHERE m.organization_id=organizations.id
        AND m.identity_issuer=NULLIF(current_setting('shelf.issuer',true),'')
        AND m.identity_subject=NULLIF(current_setting('shelf.subject',true),'')
    )
);
