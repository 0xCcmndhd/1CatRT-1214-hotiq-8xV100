#!/usr/bin/env python3
"""Compare two VLLM_V41_KV_DUMP directories (S1 vs S2, or S1 vs S1 control).

usage: kv_divergence_compare.py <dump-dir-A> <dump-dir-B> [rank]

The dump hook is a temporary, env-gated edit to V41PackedKV.insert_compressed in
vllm/models/deepseek_v41/kv_store.py: when VLLM_V41_KV_DUMP=<dir> is set, every
prefill call (more than 8 tokens, not inside CUDA graph capture) saves its valid
compressed-KV rows (fp16, shape [n, 512]) and their positions per source layer and
TP rank to <dir>/rank{r}-L{source:02d}-p{first_position:06d}-n{n}.pt as
{rank, source, ratio, positions, rows} (torch.save). Boot the engine with the
variable set, send the same fixed prompt, and compare the two directories.
"""
import glob
import os
import sys

import torch


def load(root, source, rank=0):
    fs = glob.glob(os.path.join(root, "rank%d-L%02d-*.pt" % (rank, source)))
    if len(fs) != 1:
        raise SystemExit("expected one dump for rank %d L%02d in %s, got %r" % (rank, source, root, fs))
    return torch.load(fs[0], map_location="cpu", weights_only=True)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    rank = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    sources = sorted({int(os.path.basename(f).split("-")[1][1:]) for f in glob.glob(os.path.join(a_dir, "rank%d-L*-*.pt" % rank))})
    for source in sources:
        a = load(a_dir, source, rank)
        b = load(b_dir, source, rank)
        if not torch.equal(a["positions"], b["positions"]):
            raise SystemExit("L%02d: positions differ" % source)
        A = a["rows"].float()
        B = b["rows"].float()
        cos = (A * B).sum(1) / (A.norm(dim=1) * B.norm(dim=1)).clamp_min(1e-12)
        rel = (A - B).norm(dim=1) / A.norm(dim=1).clamp_min(1e-12)
        print("L%02d r%d rows %5d | cos mean %.6f min %.6f p01 %.6f | relL2 mean %.4f median %.4f max %.4f | exact %.1f%% cos>0.99 %.1f%%" % (
            source, a["ratio"], A.shape[0], cos.mean(), cos.min(), cos.quantile(0.01), rel.mean(), rel.median(), rel.max(),
            float((A == B).float().mean() * 100), float((cos > 0.99).float().mean() * 100)))


if __name__ == "__main__":
    main()
