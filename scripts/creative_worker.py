"""Run the CPU worker separately from the API."""

import argparse
import os
import sys
import time

import av
import psycopg

from sightline.creative_qa.jobs import connect, run_one
from sightline.creative_qa.storage import PrivateMedia


def main():
    import dotenv

    dotenv.load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    dsn = os.getenv("CREATIVE_WORKER_DSN")
    root = os.getenv("CREATIVE_MEDIA_ROOT")
    if not dsn or not root:
        raise SystemExit("Set CREATIVE_WORKER_DSN and CREATIVE_MEDIA_ROOT.")
    if av.__version__ != "16.1.0":
        raise SystemExit("Use the pinned PyAV 16.1.0 build.")
    with connect(dsn) as db:
        if (
            db.execute("SELECT current_user AS role").fetchone()["role"]
            != "creative_qa_worker"
        ):
            raise SystemExit("Use the creative_qa_worker role.")
    store = PrivateMedia(root)
    try:
        while True:
            try:
                busy = run_one(dsn, store)
                if args.once:
                    return 0
                if not busy:
                    time.sleep(0.5)
            except psycopg.Error as exc:
                print(
                    "Creative worker database request failed",
                    exc.sqlstate or "connection",
                    file=sys.stderr,
                    flush=True,
                )
                if args.once:
                    return 1
                time.sleep(2)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
