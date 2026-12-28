"""Start a private Windows pilot database when no Shelf database is configured."""

import ctypes
from ctypes import wintypes
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile

from dotenv import load_dotenv


class Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def dpapi(data, *, decrypt):
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source, result = Blob(len(data), buf), Blob()
    lib = ctypes.windll.crypt32
    call = lib.CryptUnprotectData if decrypt else lib.CryptProtectData
    if not call(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError("Windows could not access this user's pilot database credential")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(result.data, ctypes.c_void_p))


def credentials(root):
    path = root / "database.credentials"
    if not path.exists():
        if (root / "pgdata" / "PG_VERSION").exists():
            raise RuntimeError("Restore the pilot credential for this existing cluster")
        secret = (secrets.token_urlsafe(32) + "\n" + secrets.token_urlsafe(32)).encode()
        with path.open("xb") as out:
            out.write(dpapi(secret, decrypt=False))
    return dpapi(path.read_bytes(), decrypt=True).decode().splitlines()


@contextmanager
def pilot_database(root, bin_dir, port):
    import msvcrt
    import psycopg
    from psycopg import sql
    from scripts.migrate_shelf import apply_migrations

    root.mkdir(exist_ok=True, parents=True)
    data = root / "pgdata"
    with (root / "pilot.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            raise RuntimeError(
                "A Shelf launcher already holds this pilot directory"
            ) from err
        owner, app = credentials(root)
        if not (data / "PG_VERSION").exists():
            with tempfile.NamedTemporaryFile(dir=root, delete_on_close=False) as pwfile:
                pwfile.write((owner + "\n").encode())
                pwfile.close()
                subprocess.run(
                    [
                        str(bin_dir / "initdb.exe"),
                        "-D",
                        str(data),
                        "-U",
                        "shelf_owner",
                        "--auth=scram-sha-256",
                        "--pwfile=" + pwfile.name,
                        "--encoding=UTF8",
                        "--locale=C",
                    ],
                    check=True,
                )
        ctl = [str(bin_dir / "pg_ctl.exe"), "-D", str(data)]
        subprocess.run(
            ctl
            + [
                "-l",
                str(root / "postgres.log"),
                "-o",
                f"-h 127.0.0.1 -p {port}",
                "-w",
                "start",
            ],
            check=True,
        )
        try:
            with psycopg.connect(
                host="127.0.0.1",
                port=port,
                dbname="postgres",
                user="shelf_owner",
                password=owner,
                connect_timeout=4,
            ) as c:
                apply_migrations(c)
                if not c.execute(
                    "SELECT 1 FROM pg_roles WHERE rolname='shelf_app'"
                ).fetchone():
                    c.execute(
                        sql.SQL("CREATE ROLE shelf_app LOGIN PASSWORD {}").format(
                            sql.Literal(app)
                        )
                    )
                c.execute("GRANT USAGE ON SCHEMA shelf TO shelf_app")
                c.execute("GRANT SELECT ON shelf.schema_migrations TO shelf_app")
                c.execute("""GRANT SELECT, INSERT, UPDATE ON shelf.organizations, shelf.customer_accounts,
                          shelf.studies,shelf.products,shelf.pack_assets,shelf.participants,shelf.participant_invitations,
                          shelf.consent_records,shelf.participant_sessions,shelf.product_aois TO shelf_app""")
                c.execute(
                    "GRANT SELECT (session_id, idempotency_key), INSERT "
                    "ON shelf.shopping_clicks TO shelf_app"
                )
                c.execute(
                    "GRANT SELECT, INSERT, UPDATE, DELETE ON shelf.organization_members,shelf.study_products TO shelf_app"
                )
            yield f"postgresql://shelf_app:{app}@127.0.0.1:{port}/postgres"
        finally:
            subprocess.run(ctl + ["-w", "-m", "fast", "stop"], check=True)


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    if os.getenv("SHELF_DATABASE_URL"):
        from scripts.serve_shelf import main as serve

        serve()
        return
    if os.name != "nt" or os.getenv("SIGHTLINE_ENV", "development") != "development":
        raise SystemExit("Configure SHELF_DATABASE_URL for this installation.")
    found = shutil.which("initdb.exe")
    if found:
        bin_dir = Path(found).parent
    else:
        installs = Path(os.environ["ProgramFiles"], "PostgreSQL")
        choices = sorted(
            (
                p
                for p in installs.glob("*/bin/initdb.exe")
                if p.parents[1].name.isdigit()
            ),
            key=lambda p: int(p.parents[1].name),
            reverse=True,
        )
        if not choices:
            raise SystemExit("Install PostgreSQL or configure SHELF_DATABASE_URL.")
        bin_dir = choices[0].parent
    root = Path(
        os.environ.get(
            "SHELF_PILOT_HOME",
            Path(os.environ["LOCALAPPDATA"]) / "SightLine" / "ShelfPilot",
        )
    )
    port = int(os.getenv("SHELF_PILOT_DB_PORT", "35478"))
    if not 1024 <= port <= 65535:
        raise ValueError("Choose a database port from 1024 to 65535")
    with pilot_database(root, bin_dir, port) as dsn:
        env = dict(
            os.environ,
            SHELF_DATABASE_URL=dsn,
            HOST="127.0.0.1",
            SIGHTLINE_AUDIT=str(root / "audit.jsonl"),
        )
        child = subprocess.Popen(
            [sys.executable, "-B", "-m", "scripts.serve_shelf"], env=env
        )
        try:
            return child.wait()
        except KeyboardInterrupt:
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait()


if __name__ == "__main__":
    sys.exit(main())
