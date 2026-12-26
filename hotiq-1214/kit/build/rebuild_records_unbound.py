#!/usr/bin/env python
"""S2 step 1: 4-bit expert records for the Unbound build. Writes a NEW directory only.

The overlay edits only the down-projection (w2) of 64 experts in each of layers 10-38. In a record file
(L{NN}-r{r}.bin = 384 blocks of 4,874,240 bytes in expert-id order) the w2 part is the last 1,740,800
bytes of an expert's block. This copies each edited layer's four rank files and replaces exactly those
parts with data re-encoded from the edited checkpoint. Unedited layers are hard-linked.

Usage: rebuild_records_unbound.py check     (encoder proof on unedited experts; writes nothing)
       rebuild_records_unbound.py build     (the 116 files, 4 workers)
"""
import json, os, re, struct, sys, time
from multiprocessing import Pool
import numpy as np

OLD = os.environ.get("OLD_RECORDS", "/opt/1cat/unbound-build/experts-mxfp4-1214")
NEW = os.environ.get("NEW_RECORDS", "/opt/1cat/unbound-build/experts-mxfp4-1214-unbound")
EDITED_CKPT = os.environ.get("EDITED_CKPT", "/opt/model-tank/ct105/archive-20261224/dsv41-1214-unbound")
STOCK_CKPT = os.environ.get("STOCK_CKPT", "/opt/model-tank/dsv41-1214-base")
OVERLAY = os.environ.get("OVERLAY", "/opt/model-tank/nokeep-kit/deepseek_v41_1214_unbound_v2.safetensors")
EXPERT_BYTES, TP, EXPERTS = 4_874_240, 4, 384
ROWS, ROWS_TP, COLS_TP, SC_COLS, SC_TP = 5120, 2304, 288, 72, 18
W2_BYTES = ROWS * 320 + ROWS * 20
W2_OFF = EXPERT_BYTES - W2_BYTES


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.wm = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}

    def raw(self, name):
        shard = self.wm[name]
        if shard not in self.hdr:
            self.hdr[shard] = st_header(os.path.join(self.root, shard))
        h, base = self.hdr[shard]
        info = h[name]
        a, b = info["data_offsets"]
        # packed fp4 (I8/U8) and E8M0 scales (F8_E8M0) are all one byte per element: read raw bytes, as the builder did
        return np.memmap(os.path.join(self.root, shard), dtype=np.uint8, mode="r", offset=base + a, shape=(b - a,))


def w2_bytes(ck, layer, expert, rank):
    w2 = ck.raw(f"layers.{layer}.ffn.experts.{expert}.w2.weight").reshape(ROWS, COLS_TP * TP)
    sc = ck.raw(f"layers.{layer}.ffn.experts.{expert}.w2.scale").reshape(ROWS, SC_COLS)
    codes = np.zeros((ROWS, 320), np.uint8)
    codes[:, :COLS_TP] = w2[:, rank * COLS_TP:(rank + 1) * COLS_TP]
    scales = np.full((ROWS, 20), 127, np.uint8)
    scales[:, :SC_TP] = sc[:, rank * SC_TP:(rank + 1) * SC_TP]
    return codes.tobytes() + scales.tobytes()


def edited_layers():
    with open(OVERLAY, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    def get(name):
        a, b = h[name]["data_offsets"]
        with open(OVERLAY, "rb") as f:
            f.seek(8 + n + a)
            return f.read(b - a)
    out = {}
    for k in sorted(h):
        m = re.match(r"L(\d+)\.experts$", k)
        if not m:
            continue
        layer = int(m.group(1))
        scale = np.frombuffer(get(f"L{layer}.s_routed"), dtype=np.float32)
        if float(np.abs(scale).max()) == 0:
            continue
        out[layer] = np.frombuffer(get(k), dtype=np.int32).tolist()
    return out


EDITED = edited_layers()


def record_w2(layer, expert, rank):
    with open(os.path.join(OLD, f"L{layer:02d}-r{rank}.bin"), "rb") as f:
        f.seek(expert * EXPERT_BYTES + W2_OFF)
        return f.read(W2_BYTES)


def build(task):
    layer, rank = task
    ids = EDITED[layer]
    ck = Checkpoint(EDITED_CKPT)
    src = os.path.join(OLD, f"L{layer:02d}-r{rank}.bin")
    dst = os.path.join(NEW, f"L{layer:02d}-r{rank}.bin")
    data = np.fromfile(src, dtype=np.uint8)
    assert data.size == EXPERTS * EXPERT_BYTES, data.size
    for e in ids:
        o = e * EXPERT_BYTES + W2_OFF
        data[o:o + W2_BYTES] = np.frombuffer(w2_bytes(ck, layer, e, rank), dtype=np.uint8)
    data.tofile(dst)
    chk = np.fromfile(dst, dtype=np.uint8)
    assert chk.size == data.size and np.array_equal(chk, data), f"{dst}: readback differs"
    return layer, rank, len(ids)


def main():
    mode = sys.argv[1]
    t0 = time.time()
    tasks = [(l, r) for l in sorted(EDITED) for r in range(TP)]
    print(f"edited layers: {len(EDITED)} ({min(EDITED)}..{max(EDITED)}), experts/layer {sorted(set(map(len, EDITED.values())))}, "
          f"files to build {len(tasks)}, hard-link {40 * TP - len(tasks)}; w2 bytes per expert {W2_BYTES} at offset {W2_OFF}", flush=True)
    if mode == "check":
        ed, st = Checkpoint(EDITED_CKPT), Checkpoint(STOCK_CKPT)
        ok = True
        for layer in (min(EDITED), 20, max(EDITED)):
            unedited = next(e for e in range(EXPERTS) if e not in EDITED[layer])
            ref = record_w2(layer, unedited, 0)
            a = w2_bytes(ed, layer, unedited, 0) == ref
            b = w2_bytes(st, layer, unedited, 0) == ref
            e0 = EDITED[layer][0]
            c = w2_bytes(ed, layer, e0, 0) != record_w0(layer, e0) if False else (w2_bytes(ed, layer, e0, 0) != record_w2(layer, e0, 0))
            print(f"  layer {layer}: unedited expert {unedited}: edited-ckpt re-encode == S1 record: {a}; stock re-encode == S1 record: {b}; "
                  f"edited expert {e0} differs from S1 record: {c}", flush=True)
            ok &= a and b and c
        print("CHECK", "PASS" if ok else "FAIL", f"({time.time() - t0:.0f}s)")
        return
    os.makedirs(NEW, exist_ok=True)
    for layer in range(40):
        if layer in EDITED:
            continue
        for r in range(TP):
            dst = os.path.join(NEW, f"L{layer:02d}-r{r}.bin")
            if not os.path.exists(dst):
                os.link(os.path.join(OLD, f"L{layer:02d}-r{r}.bin"), dst)
    m = json.load(open(os.path.join(OLD, "manifest.json")))
    m["comment"] = "1214 MXFP4 experts: S1 records with the w2 of the Unbound-edited experts (layers 10-38, 64 per layer) re-encoded from the edited checkpoint"
    json.dump(m, open(os.path.join(NEW, "manifest.json"), "w"), indent=1)
    with Pool(4) as pool:
        for i, (layer, rank, n) in enumerate(pool.imap_unordered(build, tasks), 1):
            if i % 8 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} files, {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {len(tasks)} files in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
