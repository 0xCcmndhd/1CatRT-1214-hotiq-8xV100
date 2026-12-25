#!/usr/bin/env python
"""Prove the S2 shard copy equals the S1 shards everywhere except inside the patched tensors."""
import glob, os, sys, time
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
ORIG, COPY = "/opt/1cat/unbound-build/gsq-rco-1214", "/opt/1cat/unbound-build/gsq-rco-1214-unbound"
PATCHED = set()
for l in (7, 9, *range(10, 39)):
    PATCHED |= {f"blk.{l}.exp_probs_b.bias", f"blk.{l}.exp_probs_b_vl.bias"}
PATCHED |= {f"blk.{l}.ffn_down_shexp.weight" for l in range(10, 39)}  # 29: layers 7 and 9 are attention-only
PATCHED |= {f"blk.{l}.attn_output_b.weight" for l in (7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)}
assert len(PATCHED) == 113
t0, tot_out, tot_in, nshown = time.time(), 0, 0, 0
CH = 32 << 20
for name in sorted(os.listdir(COPY)):
    if not name.endswith(".gguf"):
        continue
    a, b = os.path.join(ORIG, name), os.path.join(COPY, name)
    assert os.path.getsize(a) == os.path.getsize(b), name
    regions, seen = [], set()
    for t in gguf.GGUFReader(b, "r").tensors:
        if t.name in PATCHED:
            nbytes = int(np.prod(t.shape)) * (4 if int(t.tensor_type) == 0 else 1) if int(t.tensor_type) == 0 else os.path.getsize(b)  # placeholder
            if int(t.tensor_type) != 0:
                # quantized: row size from the gguf lib is not exposed here; infer from the next tensor or file end
                starts = sorted(int(u.data_offset) for u in gguf.GGUFReader(b, "r").tensors) + [os.path.getsize(b)]
                end = min(s for s in starts if s > int(t.data_offset))
                nbytes = end - int(t.data_offset)
            regions.append((int(t.data_offset), int(t.data_offset) + nbytes, t.name)); seen.add(t.name)
    size = os.path.getsize(b)
    ma, mb = np.memmap(a, dtype=np.uint8, mode="r", shape=(size,)), np.memmap(b, dtype=np.uint8, mode="r", shape=(size,))
    out_bad = in_diff = in_bad = 0
    pos = 0
    while pos < size:
        end = min(size, pos + CH)
        hit = [(s, e, n) for s, e, n in regions if s < end and e > pos]
        if not hit:
            if not np.array_equal(ma[pos:end], mb[pos:end]):
                out_bad += int(np.count_nonzero(ma[pos:end] != mb[pos:end]))
        else:
            neq = ma[pos:end] != mb[pos:end]
            inside = np.zeros(end - pos, bool)
            for s, e, n in hit:
                inside[max(s, pos) - pos:min(e, end) - pos] = True
            in_diff += int(np.count_nonzero(neq & inside)); out_bad += int(np.count_nonzero(neq & ~inside))
        pos = end
    tot_in += in_diff; tot_out += out_bad
    print(f"{name}: size {size} | patched tensors {len(regions)} | bytes differing inside patched regions {in_diff} | outside {out_bad}", flush=True)
    nshown += len(regions)
missing = PATCHED - seen
print(f"RESULT: patched tensors found {nshown}/113 (missing {sorted(missing)}) | bytes differing OUTSIDE patched regions: {tot_out} | inside: {tot_in} | {'PASS' if tot_out == 0 and not missing else 'FAIL'} | {time.time() - t0:.0f}s")
