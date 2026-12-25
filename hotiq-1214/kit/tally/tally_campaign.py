#!/usr/bin/env python
"""Run tally traffic on a live hot_iq engine and bracket each kind with stats marks.

Needs a boot with VLLM_NVFP4_8R_STATS=1 (run_1214.sh sets it) and NO mark file at boot.
Usage: tally_campaign.py <prefix> [--n 64] [--n-reason 32] [--kinds code,prose,reason]
Writes <tally dir>/stats/mark; each new label makes all 8 cards write a snapshot.
Labels: <prefix>-k0 before traffic, then one after each kind.
"""
import glob
import os
import sys
import time

import collect_tally as ct

PREFIX = sys.argv[1]
arg = lambda name, default: type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
N, NR = arg("--n", 64), arg("--n-reason", 32)
KINDS = (sys.argv[sys.argv.index("--kinds") + 1].split(",") if "--kinds" in sys.argv else ["code", "prose", "reason"])
STATS = "/opt/1cat/unbound-build/tally-1214/stats"
cap = lambda s: s[0].upper() + s[1:]


def mark(label):
    with open(os.path.join(STATS, "mark"), "w") as f:
        f.write(label + "\n")
    deadline = time.time() + 90
    while time.time() < deadline:
        files = glob.glob(os.path.join(STATS, f"snap-{label}-s*-r*.npz"))
        if len(files) >= 8:
            return sorted(os.path.basename(f)[len(f"snap-{label}-"):-4] for f in files)
        time.sleep(1)
    raise SystemExit(f"snapshots for label {label} did not appear: {files}")


def chat(prompt, max_tokens, thinking):
    body = {"model": ct.MID, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 1.0, "top_p": 0.95, "chat_template_kwargs": {"thinking": thinking}}
    s, r = ct.post("/v1/chat/completions", body)
    if s != 200:
        raise SystemExit(f"request failed: {s} {r}")
    return r["usage"]["completion_tokens"]


code = ct.prompts_for(ct.CODE_TASKS, ct.CODE_VARIANTS, N)
prose = ct.prompts_for(ct.PROSE_TOPICS, ct.PROSE_VARIANTS, N)
reason = [f"{cap(ct.CODE_TASKS[i])}. Think it through, then give the final answer with code." for i in range(NR // 2)] + \
         [f"{cap(ct.PROSE_TOPICS[i])}? Think it through step by step, then answer." for i in range(NR // 2)]
plan = {"code": (code, 256, False), "prose": (prose, 256, False), "reason": (reason, 512, True)}

print(f"k0 snapshots from: {mark(f'{PREFIX}-k0')}", flush=True)
for k, kind in enumerate(KINDS, start=1):
    prompts, max_tokens, thinking = plan[kind]
    t0, toks = time.time(), 0
    for i, p in enumerate(prompts):
        toks += chat(p, max_tokens, thinking)
        if (i + 1) % 16 == 0:
            print(f"  {kind}: {i + 1}/{len(prompts)} requests, {toks} tokens, {time.time() - t0:.0f}s", flush=True)
    print(f"== {kind}: {len(prompts)} requests, {toks} tokens in {time.time() - t0:.0f}s -> k{k} snapshots from: "
          f"{mark(f'{PREFIX}-k{k}')}", flush=True)
