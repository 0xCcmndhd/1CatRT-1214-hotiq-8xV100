#!/usr/bin/env python
"""Compare two captures made by fidelity_run.py. Usage: fidelity_compare.py <tagA> <tagB>"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
A, B = sys.argv[1], sys.argv[2]
load = lambda stem, tag: json.load(open(os.path.join(HERE, f"{stem}-{tag}.json")))
ga = {g["id"]: g for g in load("out", A)}
gb = {g["id"]: g for g in load("out", B)}
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")



def toks(g):
    return g["token_ids"] if g.get("token_ids") else g.get("tokens") or []


def first_div(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) == len(b) else n  # identical up to the shorter one


print(f"== generations: {A} (reference) vs {B}")
for kind in ("prose", "code", "fact"):
    ids = sorted(i for i in ga if i in gb and ga[i]["kind"] == kind)
    rows = []
    for i in ids:
        x, y = toks(ga[i]), toks(gb[i])
        d = first_div(x, y)
        rows.append((i, d, len(x) == len(y) and d == len(x), x, y))
    if not rows:
        continue
    n = len(rows)
    ident = sum(r[2] for r in rows)
    a32 = sum(r[1] >= min(32, len(r[3])) for r in rows) / n
    a64 = sum(r[1] >= min(64, len(r[3])) for r in rows) / n
    fd = mean([min(r[1], 128) for r in rows])
    print(f"  {kind:5s} n={n} identical={ident} first-div(mean,cap128)={fd:6.1f}  agree>=32tok={a32:.0%} agree>=64tok={a64:.0%}")
    print(f"        decode {mean(ga[i]['decode_tok_s'] for i in ids):6.1f} -> {mean(gb[i]['decode_tok_s'] for i in ids):6.1f} tok/s   "
          f"accept {mean(ga[i]['per_draft_accept'] for i in ids):5.1f}% -> {mean(gb[i]['per_draft_accept'] for i in ids):5.1f}%   "
          f"round {mean(ga[i]['ms_per_round'] for i in ids):5.1f} -> {mean(gb[i]['ms_per_round'] for i in ids):5.1f} ms")
    ca = sum(1 for i in ids if ga[i]["correct"]); cb = sum(1 for i in ids if gb[i]["correct"])
    nc = sum(1 for i in ids if ga[i]["correct"] is not None)
    if nc:
        print(f"        checkable answers correct: {ca}/{nc} -> {cb}/{nc}")
    for i, d, same, x, y in rows:
        if not same:
            print(f"        {i}: diverges at token {d} | A: {''.join(map(str, x[d:d+6]))[:70]!r} | B: {''.join(map(str, y[d:d+6]))[:70]!r}")

try:
    pa = {p["name"]: p for p in load("ppl", A)}
    pb = {p["name"]: p for p in load("ppl", B)}
    print(f"== teacher-forced on identical text: {A} (reference) vs {B}")
    for cat in ("code", "prose_tech", "prose_legal"):
        names = [k for k in pa if k in pb and pa[k]["category"] == cat and pa[k].get("ppl") and pb[k].get("ppl")]
        if not names:
            continue
        n = sum(pa[k]["scored"] for k in names)
        la = sum(math.log(pa[k]["ppl"]) * pa[k]["scored"] for k in names) / n
        lb = sum(math.log(pb[k]["ppl"]) * pb[k]["scored"] for k in names) / n
        ha = sum(pa[k]["top1_hit_rate"] * pa[k]["scored"] for k in names) / n
        hb = sum(pb[k]["top1_hit_rate"] * pb[k]["scored"] for k in names) / n
        agree = sum(sum(x == y for x, y in zip(pa[k]["top1"], pb[k]["top1"])) for k in names) / n
        print(f"  {cat:11s} tokens={n}  ppl {math.exp(la):.4f} -> {math.exp(lb):.4f} ({100 * (math.exp(lb - la) - 1):+.1f}%)  "
              f"top1-hit {ha:.3f} -> {hb:.3f}  same top-1 prediction {agree:.1%}")
except FileNotFoundError as e:
    print("ppl:", e)
