"""Issue a short-lived operator token locally in a trusted shell."""

import argparse
import os
from uuid import uuid4

from sightline.api.auth import issue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject")
    parser.add_argument("--role", choices=["viewer", "operator", "admin"], default="viewer")
    parser.add_argument("--minutes", type=int, default=15)
    options = parser.parse_args()
    key = os.environ.get("SIGHTLINE_JWT_SECRET", "")
    if len(key) < 32 or not 1 <= options.minutes <= 60 or not 0 < len(options.subject.strip()) <= 128:
        parser.error(
            "provide a configured secret, a subject of 1–128 characters and a duration of 1–60 minutes"
        )
    scopes = {"viewer": ["stream:read"], "operator": ["stream:read", "stream:write"], "admin": ["admin"]}
    print(issue(key, options.subject, scopes[options.role], ttl_s=60 * options.minutes, jti=uuid4().hex))


if __name__ == "__main__":
    main()
