"""Loopback handshake verification. Set SIGHTLINE_TEST_TLS to an isolated test PKI directory."""
import os
import ssl
import socket
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path

import uvicorn
import pytest
from scripts.serve import tls_options
from sightline.api.server import Settings,create_app


def test_partial_tls_configuration_fails():
    for option in ("SIGHTLINE_TLS_CERT","SIGHTLINE_TLS_KEY","SIGHTLINE_CLIENT_CA"):
        with pytest.raises(RuntimeError):
            tls_options({option:"test"})


def test_loopback_mtls(tmp_path):
    path=os.environ.get("SIGHTLINE_TEST_TLS")
    if not path:
        pytest.skip("requires a disposable test CA and server/client certificates")
    root=Path(path)
    options=tls_options({"SIGHTLINE_TLS_CERT":root/"server.pem","SIGHTLINE_TLS_KEY":root/"server.key",
                         "SIGHTLINE_CLIENT_CA":root/"ca.pem"})
    app=create_app(Settings(environment="production",jwt_secret="x"*40,webhook_secret="y"*40,
                            audit_path=str(tmp_path/"audit.jsonl")))
    server=uvicorn.Server(uvicorn.Config(app,log_level="error",**options))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        addr="https://127.0.0.1:"+str(listener.getsockname()[1])+"/readyz"
        t=threading.Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
        t.start()
        try:
            for _ in range(100):
                if server.started:break
                time.sleep(.05)
            assert server.started
            def connect(ctx):
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),urllib.request.HTTPSHandler(context=ctx))
                with opener.open(addr,timeout=4) as r:
                    return r.status
            ctx=ssl.create_default_context(cafile=str(root/"ca.pem"))
            with pytest.raises(OSError):
                connect(ctx)
            ctx.load_cert_chain(root/"client.pem",root/"client.key")
            assert connect(ctx)==200
            ctx.maximum_version=ssl.TLSVersion.TLSv1_2
            with pytest.raises(OSError):
                connect(ctx)
        finally:
            server.should_exit=True
            t.join(6)
            assert not t.is_alive()
