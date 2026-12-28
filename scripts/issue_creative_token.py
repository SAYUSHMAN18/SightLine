"""Issue a short-lived scoped Creative QA operator credential."""

import argparse
from uuid import uuid4

from sightline.api.auth import issue


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--secret", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--role", choices=("viewer", "operator", "admin"), default="viewer")
    parser.add_argument("--minutes", type=int, default=60)
    args = parser.parse_args(argv)
    if not 1 <= args.minutes <= 1440:
        parser.error("--minutes must be between 1 and 1440")
    scopes = {
        "viewer": ["creative:read"],
        "operator": ["creative:read", "creative:write"],
        "admin": ["admin"],
    }
    print(issue(
        args.secret,
        args.subject,
        scopes[args.role],
        identity_issuer="creative-operator",
        ttl_s=args.minutes * 60,
        jti=uuid4().hex,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
