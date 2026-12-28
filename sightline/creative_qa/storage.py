"""Immutable private media on a mounted volume. Paths use server-generated UUIDs."""

from pathlib import Path
import os
from uuid import UUID


def native_path(path):
    value = str(path)
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return value
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


class PrivateMedia:
    def __init__(self, root):
        self.root = Path(native_path(Path(root).expanduser().resolve()))
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, org, version):
        from uuid import UUID

        return self.root / str(UUID(str(org))) / (str(UUID(str(version))) + ".mp4")

    def reference_path(self, org, reference, media_type):
        from uuid import UUID

        extensions = {"image/png": ".png", "image/jpeg": ".jpg"}
        if media_type not in extensions:
            raise ValueError("Unsupported product-reference media type")
        folder = self.root / str(UUID(str(org))) / "references"
        return folder / (str(UUID(str(reference))) + extensions[media_type])

    def delete_campaign(self, org, export_versions, references):
        """Delete campaign-owned media after PostgreSQL records are committed."""
        org = str(UUID(str(org)))
        for version in export_versions:
            path = self.path(org, version)
            if path.is_file():
                path.unlink()
        for reference in references:
            path = self.reference_path(
                org,
                reference["id"],
                reference["media_type"],
            )
            if path.is_file():
                path.unlink()
