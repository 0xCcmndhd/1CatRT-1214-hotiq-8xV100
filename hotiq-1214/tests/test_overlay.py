#!/usr/bin/env python3
"""CPU test of the hotiq-1214 overlay: MANIFEST, files/, patches, apply.sh, rollback.sh.

Self-contained: reverse-applies the patches to a copy of the live tree to rebuild the
baseline, then runs apply.sh and rollback.sh on it and checks every hash.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OVERLAY = os.path.dirname(HERE)
REPO = os.path.dirname(OVERLAY)
LIVE = os.path.join(REPO, "vllm")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(OVERLAY, "MANIFEST"))
        if l.strip() and not l.startswith("#")]
assert rows, "empty MANIFEST"

# 1. the overlay's own files
for rel, base, new in rows:
    p = os.path.join(OVERLAY, "files", rel)
    assert os.path.exists(p), f"missing overlay file {rel}"
    assert sha(p) == new, f"overlay file {rel} sha mismatch"

# 2. the live tree has the overlay applied
for rel, base, new in rows:
    p = os.path.join(LIVE, rel)
    assert os.path.exists(p), f"missing live file {rel}"
    assert sha(p) == new, f"live file {rel} does not match the overlay new sha"

# 3. reverse the patches on a temp copy -> baseline; apply.sh; rollback.sh
tmp = tempfile.mkdtemp(prefix="hotiq-overlay-test-")
try:
    src = os.path.join(tmp, "src", "vllm")
    venv = os.path.join(tmp, "venv", "vllm")
    for t in (src, venv):
        for rel, base, new in rows:
            d = os.path.join(t, rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(os.path.join(LIVE, rel), d)
    patches = sorted(os.listdir(os.path.join(OVERLAY, "patches")))
    for pn in reversed(patches):
        r = subprocess.run(["patch", "-R", "-p1", "-s", "-d", os.path.join(tmp, "src"),
                            "-i", os.path.join(OVERLAY, "patches", pn)],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"reverse patch {pn} failed: {r.stdout} {r.stderr}"
    for rel, base, new in rows:
        p = os.path.join(src, rel)
        if base == "NEW":
            assert not os.path.exists(p), f"{rel} should be absent at baseline"
        else:
            assert sha(p) == base, f"{rel} baseline sha mismatch after reverse patch"
    shutil.rmtree(venv)
    shutil.copytree(src, venv)
    backup = os.path.join(tmp, "backup")
    r = subprocess.run(["bash", os.path.join(OVERLAY, "apply.sh"), src, venv, backup],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"apply.sh failed: {r.stdout} {r.stderr}"
    for rel, base, new in rows:
        for t in (src, venv):
            assert sha(os.path.join(t, rel)) == new, f"apply: {t}/{rel} not new"
    r = subprocess.run(["bash", os.path.join(OVERLAY, "rollback.sh"), src, venv, backup],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"rollback.sh failed: {r.stdout} {r.stderr}"
    for rel, base, new in rows:
        for t in (src, venv):
            p = os.path.join(t, rel)
            if base == "NEW":
                assert not os.path.exists(p), f"rollback: {t}/{rel} should be absent"
            else:
                assert sha(p) == base, f"rollback: {t}/{rel} not baseline"
    print(f"overlay test OK: {len(rows)} files, {len(patches)} patches, apply + rollback verified")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
