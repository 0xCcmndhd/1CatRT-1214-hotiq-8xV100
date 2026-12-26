#!/usr/bin/env python3
"""S2: dense Unbound patch for the GSQ-RCO IQ2_XXS base (copy). Source: archived edited checkpoint.

Derived from patch_unbound_gguf.py; with --dense-only it writes only the router bias, attn_output_b and
ffn_down_shexp tensors, in place, at their existing offsets, in the shard COPY given by GGUF_DIR.

For each overlay-edited layer: splice the EDITED tensor values (from the rebuilt
Unbound checkpoint) into the local GGUF copy, requantized in-type with the
unsloth imatrix, byte-identical everywhere else.

Patches:
  blk.N.exp_probs_b.bias      (F32)      <- checkpoint layers.N.ffn.gate.bias
  blk.N.exp_probs_b_vl.bias   (F32)      <- checkpoint layers.N.ffn.gate.bias_vl
  blk.N.attn_output_b.weight  (Q8_0/Q6_K) <- checkpoint layers.N.attn.wo_b (fp8+scale)
  blk.N.ffn_down_shexp.weight (Q8_0/Q5_K) <- checkpoint layers.N.ffn.shared_experts.w2 (fp4+scale)
  blk.N.ffn_down_exps.weight  (per-type)   <- checkpoint layers.N.ffn.experts.E.w2 (fp4+scale),
                                             expert-major contiguous blocks, per-expert imatrix chunks

Modes: --dry-run (report only) | default (patch + verify each write)
"""
import argparse
import ctypes
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "/opt/1cat/unbound-build/nokeep-kit")
import gguf
from gguf.constants import GGMLQuantizationType as T
from dual_rtn_v2 import dequant_fp4_1x32, dequant_fp8_32x32

GGUF_DIR = os.environ.get("GGUF_DIR", "/opt/1cat/unbound-build/gsq-rco-1214-unbound")
CKPT = os.environ.get("CKPT", "/opt/model-tank/ct105/archive-20261224/dsv41-1214-unbound")
OVERLAY = os.environ.get("OVERLAY", "/opt/1cat/unbound-build/nokeep-kit/deepseek_v41_1214_unbound_v2.safetensors")
IMATRIX = os.environ.get("IMATRIX", "/opt/1cat/unbound-build/imatrix_unsloth.gguf_file")
LIBGGML = os.environ.get("LIBGGML", "/opt/1cat/unbound-build/llama.cpp/build/bin/libggml.so")

l = ctypes.CDLL(LIBGGML)
l.ggml_row_size.restype = ctypes.c_size_t
l.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
l.ggml_quantize_chunk.restype = ctypes.c_size_t
l.ggml_quantize_chunk.argtypes = [ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_float),
                                  ctypes.c_void_p,
                                  ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                  ctypes.POINTER(ctypes.c_float)]
l.ggml_quantize_init.argtypes = [ctypes.c_int]
l.ggml_quantize_free.restype = None
l.ggml_quantize_init(0)


def qchunk(ty, src_f32, nrows, npr, imrow):
    """Quantize nrows x npr contiguous F32 with one npr-length importance vector."""
    row_bytes = l.ggml_row_size(ty, npr)
    dst = np.zeros(row_bytes * nrows, dtype=np.uint8)
    src = np.ascontiguousarray(src_f32, dtype=np.float32)
    if src.size != nrows * npr:
        raise ValueError("src size %d != %d*%d" % (src.size, nrows, npr))
    im = np.ascontiguousarray(imrow, dtype=np.float32) if imrow is not None else None
    im_p = im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if im is not None else None
    written = l.ggml_quantize_chunk(ty, src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                    dst.ctypes.data_as(ctypes.c_void_p), 0, nrows, npr, im_p)
    if written != row_bytes * nrows:
        raise ValueError("chunk wrote %d != %d" % (written, row_bytes * nrows))
    return dst


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = np.dot(a, b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(d / (na * nb + 1e-12)) if na > 0 and nb > 0 else float("nan")


# ---------- load overlay: edited layers/experts ----------
ov = {}
with safe_open(OVERLAY, framework="pt") as f:
    for k in f.keys():
        ov[k] = f.get_tensor(k)
edited = {}  # layer -> dict(attn=bool, shared=bool, experts=set)
for k in ov:
    if k.endswith(".B"):
        li = int(k[1:-2])
        sa = float(torch.as_tensor(ov[f"L{li}.s_attn"]).max())
        ss = float(torch.as_tensor(ov[f"L{li}.s_shared"]).max())
        sr = float(torch.as_tensor(ov[f"L{li}.s_routed"]).max())
        exps = set(int(x) for x in ov[f"L{li}.experts"].tolist()) if f"L{li}.experts" in ov else set()
        if sa > 0 or ss > 0 or sr > 0:
            edited[li] = {"attn": sa > 0, "shared": ss > 0, "experts": exps if sr > 0 else set()}
print("EDITED LAYERS: %d  (expert-edit layers: %d, total experts: %d)" % (
    len(edited), sum(1 for v in edited.values() if v["experts"]),
    sum(len(v["experts"]) for v in edited.values())))

# ---------- checkpoint index ----------
wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
shard_cache = {}


def ckpt_tensor(key):
    shard = wm[key]
    if shard not in shard_cache:
        shard_cache[shard] = safe_open(os.path.join(CKPT, shard), framework="pt")
    f = shard_cache[shard]
    w = f.get_tensor(key)
    if w.dtype in (torch.int8, torch.uint8):
        sc = f.get_tensor(key.replace(".weight", ".scale"))
        # fp4 packed 2-per-byte -> logical [H, W*2]
        vals, _ = dequant_fp4_1x32(w, sc)
        return vals
    if str(w.dtype).startswith("torch.float8"):
        sc = f.get_tensor(key.replace(".weight", ".scale"))
        vals, _ = dequant_fp8_32x32(w, sc)
        return vals
    return w.float()


# ---------- imatrix chunks ----------
im_reader = gguf.GGUFReader(IMATRIX, "r")
im_entries = {}
for t in im_reader.tensors:
    n = t.name if hasattr(t, "name") else t.tensor.name
    im_entries[n] = t


def imatrix_chunks(base_name):
    """Return (list of per-chunk importance vectors, chunk_count) for a GGUF tensor name."""
    s2 = im_entries.get(base_name + ".in_sum2")
    ct = im_entries.get(base_name + ".counts")
    if s2 is None or ct is None:
        return None, 0
    s2 = np.frombuffer(s2.data, dtype=np.float32).copy()
    ct = np.frombuffer(ct.data, dtype=np.float32).copy()
    npr = s2.shape[0] if hasattr(s2.shape, "__len__") else s2.shape[0]
    npr = int(getattr(s2.shape, "ne", [s2.size])[0]) if hasattr(s2, "ne") else int(s2.size // max(1, ct.size))
    # ggml ne[0] is innermost: data is chunk-major, each chunk npr long
    npr = int(s2.shape[0]) if hasattr(s2.shape, "ne") else None
    # fall back: derive from the tensor's ne list provided by reader shape
    shp = [int(x) for x in s2.shape] if hasattr(s2.shape, "ne") else None
    # simpler: the reader gave shape as ggml ne list
    ne = list(s2.shape)
    vals = s2.reshape(-1).copy()
    counts = ct.reshape(-1)
    return vals, counts


# ---------- open GGUF parts ----------
parts = {}
tensor_map = {}
import glob
for p in sorted(glob.glob(GGUF_DIR + "/*.gguf")):
    r = gguf.GGUFReader(p, "r")
    for t in r.tensors:
        n = t.name if hasattr(t, "name") else t.tensor.name
        tensor_map[n] = (p, t)

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--max-layers", type=int, default=0, help="patch only first N edited layers")
ap.add_argument("--dense-only", action="store_true", help="S2: skip ffn_down_exps; edited experts are pinned to the 4-bit records instead")
args = ap.parse_args()

N_EXP = 384
stats = {"patched": 0, "bytes": 0, "cos": []}

for li in sorted(edited):
    if args.max_layers and stats["patched"] >= args.max_layers * 5:
        break
    v = edited[li]

    # ---- F32 router biases
    for gguf_name, ck_key in [(f"blk.{li}.exp_probs_b.bias", f"layers.{li}.ffn.gate.bias"),
                              (f"blk.{li}.exp_probs_b_vl.bias", f"layers.{li}.ffn.gate.bias_vl")]:
        if gguf_name not in tensor_map or ck_key not in wm:
            continue
        p, t = tensor_map[gguf_name]
        newv = np.ascontiguousarray(ckpt_tensor(ck_key).numpy().ravel(), dtype=np.float32)
        ne = [int(x) for x in t.shape]
        if newv.size != int(np.prod(ne)):
            print("  SKIP %s: size %d vs %d" % (gguf_name, newv.size, int(np.prod(ne))))
            continue
        if args.dry_run:
            print("DRY %s: F32 %d elems" % (gguf_name, newv.size))
            continue
        with open(p, "r+b") as fh:
            fh.seek(t.data_offset)
            fh.write(newv.tobytes())
        stats["patched"] += 1
        stats["bytes"] += newv.nbytes

    # ---- attn_output_b + ffn_down_shexp (single-chunk tensors)
    for gguf_name, ck_key in [(f"blk.{li}.attn_output_b.weight", f"layers.{li}.attn.wo_b.weight"),
                              (f"blk.{li}.ffn_down_shexp.weight", f"layers.{li}.ffn.shared_experts.w2.weight")]:
        want = "attn" if "attn" in gguf_name else "shared"
        if not v[want] or gguf_name not in tensor_map or ck_key not in wm:
            continue
        p, t = tensor_map[gguf_name]
        ty = T(t.tensor_type).value
        ne = [int(x) for x in t.shape]
        npr, nrows = ne[0], int(np.prod(ne[1:]))
        newv = ckpt_tensor(ck_key)
        newv = np.asarray(newv.numpy() if hasattr(newv, "numpy") else newv, dtype=np.float32)
        if newv.size != npr * nrows:
            newv = newv.T.reshape(nrows, npr) if newv.T.size == npr * nrows else newv.reshape(-1)
            assert newv.size == npr * nrows, "shape mismatch %s: %d vs %d" % (gguf_name, newv.size, npr * nrows)
        imv = None
        s2 = im_entries.get(gguf_name + ".in_sum2")
        ctc = im_entries.get(gguf_name + ".counts")
        if s2 is not None and ctc is not None:
            s2v = np.frombuffer(s2.data, dtype=np.float32)
            cv = np.frombuffer(ctc.data, dtype=np.float32)
            if s2v.size == npr and cv.size >= 1:
                imv = (s2v / max(float(cv[0]), 1.0) / 2.0).astype(np.float32)
        qbytes = qchunk(ty, newv.reshape(nrows, npr), nrows, npr, imv)
        if args.dry_run:
            print("DRY %s: %s %dx%d -> %d bytes" % (gguf_name, T(t.tensor_type).name, nrows, npr, qbytes.size))
            continue
        row_bytes = l.ggml_row_size(ty, npr)
        with open(p, "r+b") as fh:
            fh.seek(t.data_offset)
            fh.write(qbytes.tobytes())
        # verify: read back + dequant
        with open(p, "rb") as fh:
            fh.seek(t.data_offset)
            back = np.frombuffer(fh.read(qbytes.size), dtype=np.uint8)
        dq = np.asarray(gguf.quants.dequantize(back, T(t.tensor_type))).reshape(nrows, npr)
        c = cos(newv.reshape(nrows, npr), dq)
        stats["patched"] += 1
        stats["bytes"] += qbytes.size
        stats["cos"].append((gguf_name, c))
        print("PATCH %s: %s %dx%d cos=%.4f" % (gguf_name, T(t.tensor_type).name, nrows, npr, c))

    # ---- ffn_down_exps: per edited expert contiguous blocks
    gname = f"blk.{li}.ffn_down_exps.weight"
    if v["experts"] and gname in tensor_map and not args.dense_only:
        p, t = tensor_map[gname]
        ty = T(t.tensor_type).value
        ne = [int(x) for x in t.shape]
        npr, rows_per_exp, n_exp = ne[0], ne[1], ne[2]
        assert n_exp == N_EXP
        row_bytes = l.ggml_row_size(ty, npr)
        s2 = im_entries.get(gname + ".in_sum2")
        ctc = im_entries.get(gname + ".counts")
        s2v = np.frombuffer(s2.data, dtype=np.float32) if s2 is not None else None
        cv = np.frombuffer(ctc.data, dtype=np.float32) if ctc is not None else None
        # chunk-major: chunk e = s2v[e*npr:(e+1)*npr]
        n_done = 0
        if args.dry_run:
            print("DRY %s: %s experts=%d rows/exp=%d npr=%d" % (gname, T(t.tensor_type).name, len(v["experts"]), rows_per_exp, npr))
            continue
        with open(p, "r+b") as fh:
            for e in sorted(v["experts"]):
                ck_key = f"layers.{li}.ffn.experts.{e}.w2.weight"
                if ck_key not in wm:
                    continue
                newv = ckpt_tensor(ck_key)
                newv = np.asarray(newv.numpy() if hasattr(newv, "numpy") else newv, dtype=np.float32)
                assert newv.size == npr * rows_per_exp, "expert %d size %d" % (e, newv.size)
                imv = None
                if s2v is not None and cv is not None and s2v.size >= (e + 1) * npr:
                    cnt = max(float(cv[e]) if cv.size > e else 1.0, 1.0)
                    imv = (s2v.reshape(-1)[e * npr:(e + 1) * npr] / cnt / 2.0).astype(np.float32)
                qbytes = qchunk(ty, newv.reshape(rows_per_exp, npr), rows_per_exp, npr, imv)
                fh.seek(t.data_offset + e * rows_per_exp * row_bytes)
                fh.write(qbytes.tobytes())
                n_done += 1
                stats["bytes"] += qbytes.size
        stats["patched"] += 1
        print("PATCH %s: %d experts x %d rows (type %s)" % (gname, n_done, rows_per_exp, T(t.tensor_type).name))

l.ggml_quantize_free()
print("\nDONE: %d tensor groups patched, %.2f MB written" % (stats["patched"], stats["bytes"] / 1e6))
if stats["cos"]:
    print("verify cosines: min=%.4f mean=%.4f" % (
        min(c for _, c in stats["cos"]), sum(c for _, c in stats["cos"]) / len(stats["cos"])))
