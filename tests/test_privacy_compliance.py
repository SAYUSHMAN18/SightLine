import json, time
import pytest
from sightline.privacy.audit import AuditLog, verify_chain, RETENTION_S
from sightline.privacy.consent import ConsentStore, ConsentError, gate_stream_activation
from sightline.privacy import webhooks as wh
from sightline.compliance import sbom, redlines
from pathlib import Path


# ---------------- audit chain (FR-21) --------------------------------------
def make_log(tmp_path, n=6):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(n):
        log.append("admin", "config.edit", {"i": i})
    return log


def lines(p): return Path(p).read_text().splitlines()


def test_clean_chain_verifies(tmp_path):
    log = make_log(tmp_path); r = verify_chain(log.path)
    assert r.ok and r.entries == 6 and r.head == log.head


def test_detects_modified_entry(tmp_path):
    log = make_log(tmp_path); L = lines(log.path)
    rec = json.loads(L[2]); rec["actor"] = "mallory"; L[2] = json.dumps(rec, sort_keys=True)
    Path(log.path).write_text("\n".join(L) + "\n")
    r = verify_chain(log.path); assert not r.ok and r.broken_at_seq == 3


def test_detects_deleted_middle_entry(tmp_path):
    log = make_log(tmp_path); L = lines(log.path); del L[2]
    Path(log.path).write_text("\n".join(L) + "\n")
    assert not verify_chain(log.path).ok


def test_detects_reordered_entries(tmp_path):
    log = make_log(tmp_path); L = lines(log.path); L[1], L[2] = L[2], L[1]
    Path(log.path).write_text("\n".join(L) + "\n")
    assert not verify_chain(log.path).ok


def test_tail_truncation_needs_anchor(tmp_path):
    log = make_log(tmp_path); head, n = log.head, 6
    L = lines(log.path)[:-2]; Path(log.path).write_text("\n".join(L) + "\n")
    assert verify_chain(log.path).ok                                  # chain alone cannot see this (documented limit)
    assert not verify_chain(log.path, expected_head=head).ok          # anchored checkpoint does
    assert not verify_chain(log.path, expected_count=n).ok


def test_checkpoint_is_hmac_signed(tmp_path):
    log = make_log(tmp_path); cp1 = log.checkpoint(b"k"); cp2 = log.checkpoint(b"other")
    assert cp1["sig"] != cp2["sig"] and cp1["head"] == log.head


def test_prune_keeps_chain_verifiable_and_drops_only_expired(tmp_path):
    now = [1_000_000_000.0]
    log = AuditLog(tmp_path / "b.jsonl", clock=lambda: now[0])
    for i in range(3): log.append("a", "old", {"i": i})
    now[0] += RETENTION_S + 10
    for i in range(3): log.append("a", "new", {"i": i})
    assert log.prune() == 3
    r = verify_chain(log.path); assert r.ok and r.entries == 3
    log2 = AuditLog(log.path, clock=lambda: now[0]); log2.append("a", "after", {})
    assert verify_chain(log.path).ok                                   # appending after prune still chains


def test_log_reopen_continues_chain(tmp_path):
    log = make_log(tmp_path, 3); AuditLog(log.path).append("x", "y", {})
    assert verify_chain(log.path).ok and verify_chain(log.path).entries == 4


# ---------------- consent gate (FR-22, B-04) ---------------------------------
def test_minor_stream_blocked_without_valid_consent():
    s = ConsentStore()
    with pytest.raises(ConsentError): gate_stream_activation("cam1", True, None, s)
    with pytest.raises(ConsentError): gate_stream_activation("cam1", True, "cns_deadbeef", s)       # unknown ref
    s.register("cns_deadbeef", "cam1")
    ctx = gate_stream_activation("cam1", True, "cns_deadbeef", s)
    assert ctx["policy_tag"] == "dpdp_sec9_minor_verified" and ctx["age_context_minor"] is True
    with pytest.raises(ConsentError): gate_stream_activation("cam2", True, "cns_deadbeef", s)      # wrong stream
    s.revoke("cns_deadbeef")
    with pytest.raises(ConsentError): gate_stream_activation("cam1", True, "cns_deadbeef", s)
    s.register("cns_00000001", "cam1", expires_at=time.time() - 1)
    with pytest.raises(ConsentError): gate_stream_activation("cam1", True, "cns_00000001", s)      # expired


def test_bad_ref_format_rejected():
    with pytest.raises(ConsentError): ConsentStore().register("nope", "cam1")


# ---------------- webhooks (FR-20, B-07) -------------------------------------
BODY = b'{"type":"x"}'


def test_signature_roundtrip_and_tamper_detection():
    sig = wh.sign(BODY, "s3cret")
    assert wh.verify(BODY, sig, "s3cret")
    assert not wh.verify(BODY + b" ", sig, "s3cret")
    assert not wh.verify(BODY, sig, "other")
    assert not wh.verify(BODY, "garbage", "s3cret") and not wh.verify(BODY, "t=abc,v1=00", "s3cret")


def test_replay_window_300s():
    now = 1_800_000_000
    sig = wh.sign(BODY, "k", ts=now - 299); assert wh.verify(BODY, sig, "k", now=now)
    sig = wh.sign(BODY, "k", ts=now - 301); assert not wh.verify(BODY, sig, "k", now=now)
    sig = wh.sign(BODY, "k", ts=now + 301); assert not wh.verify(BODY, sig, "k", now=now)


def test_secret_rotation_overlap():
    ring = wh.SecretRing("old"); sig_old = wh.sign(BODY, ring.current)
    ring.rotate("new"); sig_new = wh.sign(BODY, ring.current)
    assert wh.verify(BODY, sig_old, ring.active()) and wh.verify(BODY, sig_new, ring.active())
    ring.retire_previous()
    assert not wh.verify(BODY, sig_old, ring.active()) and wh.verify(BODY, sig_new, ring.active())


def test_delivery_retries_with_backoff_then_succeeds_and_resigns():
    calls, sleeps, sigs = [], [], []
    def post(url, body, hdr):
        calls.append(1); sigs.append(hdr["X-SightLine-Signature"]); return 503 if len(calls) < 3 else 200
    r = wh.deliver("https://x", {"a": 1}, "k", post, retries=5, base_delay_s=1.0, sleep=sleeps.append)
    assert r["delivered"] and r["attempts"] == 3 and sleeps == [1.0, 2.0]
    assert all(wh.verify(b'{"a":1}', s, "k") for s in sigs)


def test_delivery_does_not_retry_4xx():
    r = wh.deliver("https://x", {}, "k", lambda *a: 400, sleep=lambda s: None)
    assert not r["delivered"] and r["attempts"] == 1


# ---------------- SBOM / red-line gates (R-03, B-02/03/09) -------------------
def test_sbom_blocks_agpl_ultralytics_nc_and_wrong_depth_variant():
    pk = [{"name": "ultralytics", "license": "AGPL-3.0"}, {"name": "numpy", "license": "BSD-3-Clause"}, {"name": "foo", "license": "GPL-3.0-only"}]
    w = [{"name": "depth-anything-v2-base", "license": "CC-BY-NC-4.0", "sha256": "a" * 64},
         {"name": "depth-anything-v2-large", "license": "Apache-2.0", "sha256": "a" * 64},
         {"name": "depth-anything-v2-small", "license": "Apache-2.0", "sha256": "a" * 64},
         {"name": "x", "license": "MIT", "sha256": "", "nc": True}]
    blocks = {f.component for f in sbom.check_packages(pk) + sbom.check_weights(w, release=True) if f.severity == "BLOCK"}
    assert {"ultralytics", "foo", "depth-anything-v2-base", "depth-anything-v2-large", "x"} <= blocks
    assert "numpy" not in blocks and "depth-anything-v2-small" not in blocks


def test_shipped_manifest_passes_dev_but_fails_release():
    m = Path(sbom.__file__).with_name("weights_manifest.json")
    assert sbom.run(str(m), release=False).ok
    assert not sbom.run(str(m), release=True).ok                     # un-pinned hashes / uncleared audits must block GA


def test_repo_has_no_banned_capabilities():
    root = Path(__file__).resolve().parents[1]
    assert redlines.scan(str(root)) == []
    assert redlines.scan.__doc__ is None or True
