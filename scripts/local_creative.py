"""Windows loopback pilot with a private PostgreSQL cluster and CPU worker."""

from contextlib import contextmanager
from hashlib import sha256
from hmac import new
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

from dotenv import load_dotenv
from scripts.local_shelf import credentials, pilot_database
from scripts.migrate_creative import provision_local


@contextmanager
def creative_database(root, bin_dir, port):
    import psycopg

    with pilot_database(root, bin_dir, port):
        owner, _ = credentials(root)
        api = new(owner.encode(), b"creative-api", sha256).hexdigest()
        worker = new(owner.encode(), b"creative-worker", sha256).hexdigest()
        base = f"127.0.0.1:{port}/postgres"
        with psycopg.connect(
            f"postgresql://shelf_owner:{owner}@{base}", connect_timeout=5
        ) as db:
            provision_local(db, api, worker)
        yield (
            f"postgresql://creative_qa_app:{api}@{base}",
            f"postgresql://creative_qa_worker:{worker}@{base}",
        )


def main():
    load_dotenv()
    if os.name != "nt" or os.getenv("SIGHTLINE_ENV", "development") != "development":
        raise SystemExit(
            "Run the configured Creative QA API and worker separately on this environment."
        )
    pg = shutil.which("initdb.exe")
    if pg:
        binaries = Path(pg).parent
    else:
        versions = list(
            Path(os.environ["ProgramFiles"], "PostgreSQL").glob("*/bin/initdb.exe")
        )
        if not versions:
            raise SystemExit(
                "Install PostgreSQL or run the API and worker with managed PostgreSQL credentials."
            )
        binaries = max(
            versions,
            key=lambda p: (
                int(p.parents[1].name) if p.parents[1].name.isdecimal() else 0
            ),
        ).parent
    root = Path(
        os.getenv(
            "CREATIVE_PILOT_HOME",
            str(Path(os.environ["LOCALAPPDATA"]) / "SightLine" / "CreativeQA"),
        )
    )
    port = int(os.getenv("CREATIVE_PILOT_DB_PORT", "35476"))
    if not 1024 <= port <= 65535:
        raise SystemExit("Choose a valid pilot PostgreSQL port.")
    import av

    if av.__version__ != "16.1.0":
        raise SystemExit("Install Creative QA's pinned runtime first.")
    with creative_database(root, binaries, port) as (api, worker):
        base = dict(
            os.environ,
            CREATIVE_HOST="127.0.0.1",
            CREATIVE_MEDIA_ROOT=str(root / "media"),
            CREATIVE_AUTH_STATE=str(root / "auth.sqlite3"),
        )
        procs = []
        try:
            for module, env_key, dsn in (
                ("creative_worker", "CREATIVE_WORKER_DSN", worker),
                ("serve_creative", "CREATIVE_APP_DSN", api),
            ):
                env = {
                    k: v
                    for k, v in base.items()
                    if k
                    not in {
                        "CREATIVE_APP_DSN",
                        "CREATIVE_WORKER_DSN",
                        "CREATIVE_MIGRATION_DSN",
                    }
                }
                env[env_key] = dsn
                procs.append(
                    subprocess.Popen(
                        [sys.executable, "-B", "-m", "scripts." + module], env=env
                    )
                )
            while all(p.poll() is None for p in procs):
                time.sleep(0.25)
            return next((p.returncode for p in procs if p.returncode), 0)
        except KeyboardInterrupt:
            return 0
        finally:
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        proc.wait(timeout=5)


if __name__ == "__main__":
    sys.exit(main())
