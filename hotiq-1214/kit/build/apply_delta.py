#!/usr/bin/env python3
"""Apply the hotiq-unbound delta to the stock files, or verify it.

The delta is two safetensors files:
  dense.safetensors   113 tensors named by their GGUF tensor name (U8 raw bytes for
                      the Q5_K tensors, F32 for the router biases)
  experts.safetensors 7,424 tensors named L{layer}.r{rank}.e{expert}.w2 (U8, 1,740,800 B)

Usage:
  apply_delta.py --check  --stock-shards DIR --stock-records DIR --delta DIR
  apply_delta.py          --stock-shards DIR --stock-records DIR --delta DIR --out DIR
  apply_delta.py --verify --s2-shards DIR --s2-records DIR --delta DIR

--check   verify the stock files and the delta against SHA256SUMS.txt; write nothing.
default   hard-link (or copy) the stock files to --out, splice the delta, verify the
          output against SHA256SUMS.txt.
--verify  check the delta tensors equal the S2 files at their offsets (byte-identical).
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

EXPERT_BYTES, W2_BYTES, W2_OFF = 4_874_240, 1_740_800, 3_133_440


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_sums(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        h, p = line.split(None, 1)
        out[p.strip()] = h
    return out


def read_safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def iter_tensors(path):
    hdr, base = read_safetensors_header(path)
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        yield name, info["dtype"], info["shape"], base + a, b - a


def gguf_offsets(shards_dir):
    import gguf
    tmap = {}
    for p in sorted(os.listdir(shards_dir)):
        if not p.endswith(".gguf"):
            continue
        r = gguf.GGUFReader(os.path.join(shards_dir, p), "r")
        for t in r.tensors:
            tmap[t.name] = (p, int(t.data_offset), int(t.n_bytes))
        del r
    return tmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-shards"); ap.add_argument("--stock-records")
    ap.add_argument("--s2-shards"); ap.add_argument("--s2-records")
    ap.add_argument("--delta", required=True); ap.add_argument("--out")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    sums = load_sums(os.path.join(a.delta, "SHA256SUMS.txt"))
    dense = os.path.join(a.delta, "dense.safetensors")
    experts = os.path.join(a.delta, "experts.safetensors")

    if a.check:
        bad = 0
        for p, h in sums.items():
            if p.startswith("stock/shards/"):
                f = os.path.join(a.stock_shards, os.path.basename(p))
            elif p.startswith("stock/records/"):
                f = os.path.join(a.stock_records, os.path.basename(p))
            elif p.startswith("delta/"):
                f = os.path.join(a.delta, os.path.basename(p))
            else:
                continue
            if not os.path.exists(f) or sha(f) != h:
                print("MISMATCH", p); bad += 1
        print("check:", "OK" if bad == 0 else f"{bad} mismatches")
        return 0 if bad == 0 else 1

    if a.verify:
        tmap = gguf_offsets(a.s2_shards)
        bad = 0; n = 0
        for name, dtype, shape, off, ln in iter_tensors(dense):
            shard, o, nbytes = tmap[name]
            with open(os.path.join(a.s2_shards, shard), "rb") as f:
                f.seek(o); b = f.read(nbytes)
            with open(dense, "rb") as f:
                f.seek(off); d = f.read(ln)
            if b != d:
                print("DENSE MISMATCH", name); bad += 1
            n += 1
        for name, dtype, shape, off, ln in iter_tensors(experts):
            li, r, e = name.split(".")[0][1:], name.split(".")[1][1:], name.split(".")[2][1:]
            with open(os.path.join(a.s2_records, f"L{int(li):02d}-r{int(r)}.bin"), "rb") as f:
                f.seek(int(e) * EXPERT_BYTES + W2_OFF); b = f.read(W2_BYTES)
            with open(experts, "rb") as f:
                f.seek(off); d = f.read(ln)
            if b != d:
                print("EXPERT MISMATCH", name); bad += 1
            n += 1
        print(f"verify: {n} tensors,", "OK" if bad == 0 else f"{bad} mismatches")
        return 0 if bad == 0 else 1

    # apply
    if not a.out:
        ap.error("--out is required unless --check or --verify")
    os.makedirs(a.out, exist_ok=True)
    for sub, src in (("shards", a.stock_shards), ("records", a.stock_records)):
        dst = os.path.join(a.out, sub)
        os.makedirs(dst, exist_ok=True)
        for p in sorted(os.listdir(src)):
            if not (p.endswith(".gguf") or p.endswith(".bin")):
                continue
            s, d = os.path.join(src, p), os.path.join(dst, p)
            if not os.path.exists(d):
                try:
                    os.link(s, d)
                except OSError:
                    shutil.copy2(s, d)
    tmap = gguf_offsets(a.stock_shards)
    for name, dtype, shape, off, ln in iter_tensors(dense):
        shard, o, nbytes = tmap[name]
        with open(dense, "rb") as f:
            f.seek(off); b = f.read(ln)
        with open(os.path.join(a.out, "shards", shard), "r+b") as f:
            f.seek(o); f.write(b)
    for name, dtype, shape, off, ln in iter_tensors(experts):
        li, r, e = name.split(".")[0][1:], name.split(".")[1][1:], name.split(".")[2][1:]
        with open(experts, "rb") as f:
            f.seek(off); b = f.read(ln)
        with open(os.path.join(a.out, "records", f"L{int(li):02d}-r{int(r)}.bin"), "r+b") as f:
            f.seek(int(e) * EXPERT_BYTES + W2_OFF); f.write(b)
    bad = 0
    for p, h in sums.items():
        if p.startswith("shards/"):
            f = os.path.join(a.out, "shards", os.path.basename(p))
        elif p.startswith("records/"):
            f = os.path.join(a.out, "records", os.path.basename(p))
        else:
            continue
        if not os.path.exists(f) or sha(f) != h:
            print("OUTPUT MISMATCH", p); bad += 1
    print("apply:", "OK" if bad == 0 else f"{bad} mismatches")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
