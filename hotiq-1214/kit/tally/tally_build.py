#!/usr/bin/env python
"""Build the planner tally from stats snapshots.

Usage: tally_build.py <out-prefix> <prefix> <k0> <k1> <k2> <k3> [--weights code,prose,reason]
snap-<k(i)>-s..-r..npz are cumulative counters; kind i's routes are snap(k(i+1)) - snap(k(i)).
Writes <out-prefix>-parts.npz (per-kind [40, 384] counts) and <out-prefix>.npz (phases=["teacher"],
counts int64 [1, 40, 384], equal weights unless --weights).
"""
import glob
import json
import sys
import time

import numpy as np

OUT, PREFIX, LABELS = sys.argv[1], sys.argv[2], sys.argv[3:7]
KINDS = ["code", "prose", "reason"]
W = [float(x) for x in sys.argv[sys.argv.index("--weights") + 1].split(",")] if "--weights" in sys.argv else [1, 1, 1]
STATS = "/opt/1cat/unbound-build/tally-1214/stats"
L, E = 40, 384


def load(label):
    out = {}
    for p in sorted(glob.glob(f"{STATS}/snap-{label}-s*-r*.npz")):
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(bytes(d["meta"]).decode())
            out[(meta["first_layer"], meta["rank"])] = (meta["boot"], d["layers"].astype(np.int64),
                                                        d["stat"].astype(np.int64), d["routes"].astype(np.int64))
    if len(out) != 8:
        raise SystemExit(f"label {label}: expected 8 snapshots, found {len(out)}: {sorted(out)}")
    return out


snaps = [load(x) for x in LABELS]
for key in snaps[0]:
    if len({s[key][0] for s in snaps}) != 1:
        raise SystemExit(f"{key}: snapshots come from different boots")


def diff(a, b, rank):
    """Routes per [layer, expert] and stat per layer between two snapshots, one TP rank."""
    counts, stat = np.zeros((L, E), np.int64), np.zeros((L, 5), np.int64)
    for first in (0, 20):
        _, layers, sa, ra = a[(first, rank)]
        _, _, sb, rb = b[(first, rank)]
        counts[layers] += rb - ra
        stat[layers] += sb - sa
    if counts.min() < 0 or stat.min() < 0:
        raise SystemExit("negative difference: snapshots are not in time order")
    return counts, stat


parts, info = {}, {}
for i, kind in enumerate(KINDS):
    counts, stat = diff(snaps[i], snaps[i + 1], 0)
    for rank in range(1, 4):
        other, _ = diff(snaps[i], snaps[i + 1], rank)
        if not np.array_equal(other, counts):
            print(f"  WARNING {kind}: TP rank {rank} differs from rank 0 by {int(np.abs(other - counts).sum())} routes")
    if not np.array_equal(counts.sum(1), stat[:, 1]):
        raise SystemExit(f"{kind}: per-expert routes do not add up to the route counter")
    parts[kind] = counts
    info[kind] = {"decode_rounds": int(stat[:, 0].sum()), "routes": int(stat[:, 1].sum()),
                  "warm_routes": int(stat[:, 4].sum()), "distinct_experts_per_layer": float(np.mean([(counts[l] > 0).sum() for l in range(L)]))}
    share = np.mean([np.sort(counts[l])[::-1][:192].sum() / max(1, counts[l].sum()) for l in range(L)])
    info[kind]["top192_share"] = float(share)

total_w = sum(W)
weighted = sum(w * parts[k] / max(1, parts[k].sum()) for k, w in zip(KINDS, W)) / total_w
tally = np.rint(weighted * 1_000_000).astype(np.int64)[None]
meta = {"source": "own decode routing via VLLM_NVFP4_8R_STATS snapshots", "kinds": info, "weights": dict(zip(KINDS, W)),
        "date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "engine": "hot_iq stock, placeholder tiers, boot " + snaps[0][(0, 0)][0]}
np.savez(f"{OUT}-parts.npz", **parts)
np.savez(f"{OUT}.npz", phases=np.array(["teacher"]), counts=tally, meta=np.array(json.dumps(meta)))
print(f"== wrote {OUT}.npz and {OUT}-parts.npz")
for k in KINDS:
    print(f"  {k:7s} rounds={info[k]['decode_rounds']:6d} routes={info[k]['routes']:7d} warm-share={info[k]['warm_routes'] / max(1, info[k]['routes']):6.1%} "
          f"distinct/layer={info[k]['distinct_experts_per_layer']:6.1f} top192-share={info[k]['top192_share']:.1%}")
hot_share = np.mean([np.sort(tally[0][l])[::-1][:192].sum() / max(1, tally[0][l].sum()) for l in range(L)])
print(f"  weighted tally: experts with any route/layer={np.mean([(tally[0][l] > 0).sum() for l in range(L)]):.1f}; "
      f"top 192 experts per layer would take {hot_share:.1%} of routes; layers with zero routes: {(tally[0].sum(1) == 0).sum()}")
