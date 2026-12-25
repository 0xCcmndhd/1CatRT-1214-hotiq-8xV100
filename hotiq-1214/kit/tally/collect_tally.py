#!/usr/bin/env python
"""Collect a routing tally for the hot_iq tier planner from the running engine.

Requires a boot with `enable-return-routed-experts: true`. Otherwise read-only.
Usage: collect_tally.py <out-prefix> [--n-gen N] [--only gen_code,gen_prose,forced]
Writes <out-prefix>-parts.npz  (counts per source, for re-weighting)
       <out-prefix>.npz        (planner tally: phases=["teacher"], counts int64 [1, 40, 384])
Three sources, equal weight: model-written code, model-written prose, teacher-forced real text.
"""
import base64
import glob
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

B = os.environ.get("BASE", "http://127.0.0.1:18042")
PREFIX = sys.argv[1]
N_GEN = int(sys.argv[sys.argv.index("--n-gen") + 1]) if "--n-gen" in sys.argv else 80
ONLY = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else {"gen_code", "gen_prose", "forced"}
L, E, K = 40, 384, 6
SCALE = 1_000_000  # tally is scaled to this many routed tokens


def get(path):
    with urllib.request.urlopen(B + path, timeout=120) as r:
        return r.read().decode()


def post(path, body, timeout=1800):
    req = urllib.request.Request(B + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:400]


MID = json.loads(get("/v1/models"))["data"][0]["id"]


def routing(ch):
    if not ch.get("routed_experts"):
        raise SystemExit("no routed_experts in response: was the server booted with enable-return-routed-experts?")
    a = np.load(io.BytesIO(base64.b64decode(ch["routed_experts"])))
    if a.ndim != 3 or a.shape[1:] != (L, K):
        raise SystemExit(f"unexpected routed_experts shape {a.shape}, expected (tokens, {L}, {K})")
    if a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= E:
        raise SystemExit(f"unexpected routed_experts dtype/range {a.dtype} {a.min()} {a.max()}")
    return a.astype(np.int64)


def tally_of(arrays):
    c = np.zeros((L, E), dtype=np.int64)
    for a in arrays:
        for layer in range(L):
            c[layer] += np.bincount(a[:, layer, :].reshape(-1), minlength=E)
    return c, int(sum(a.shape[0] for a in arrays))


CODE_TASKS = [
    "a function that reverses the order of words in a sentence",
    "a class implementing a priority queue with decrease-key",
    "a script that parses a CSV file and computes per-column statistics",
    "a recursive-descent parser for arithmetic expressions",
    "a thread-safe rate limiter",
    "a cache with both LRU eviction and per-entry time-to-live",
    "a function that pretty-prints a nested dictionary as a tree",
    "a log parser that extracts timestamps and severity levels with regular expressions",
    "a matrix multiplication routine without external libraries, with tests",
    "a small HTTP server with one endpoint that returns JSON",
    "a function that detects cycles in a directed graph",
    "an in-memory key-value store with transactions",
    "a Markdown-to-HTML converter for headings, lists and links",
    "a binary search tree with insert, delete and in-order traversal",
    "a script that backs up a directory with rotation of old copies",
    "a function that finds the longest common subsequence of two strings",
    "a retry decorator with exponential backoff and jitter",
    "a state-machine class with guarded transitions",
    "a tokenizer for a tiny Lisp-like language",
    "a function that validates IPv4 and IPv6 addresses",
    "an event emitter with once and off methods",
    "a fixed-point arithmetic helper",
    "a script that diffs two JSON files",
    "a bloom filter",
    "a function that computes the edit distance between two strings",
    "a worker-pool executor using multiprocessing",
    "a function that converts integers to Roman numerals",
    "a shell completion script for a custom command-line tool",
    "an expression evaluator using the shunting-yard algorithm",
    "a Sudoku solver using backtracking",
    "a connection pool with periodic health checks",
    "a function that computes moving averages over a stream",
    "a script that generates strong passwords with options",
    "a trie with prefix search",
    "a unit-test suite for a date helper library",
    "a function that removes near-duplicate lines from a file",
    "a command-line todo list with file persistence",
    "a concurrent pipeline built from bounded queues",
    "a function that flattens and sorts file paths",
    "a tiny template engine with variables and loops",
]
CODE_VARIANTS = [
    "Write {t}. Include docstrings and a short example.",
    "Implement {t}. Production quality, with error handling and tests.",
]
PROSE_TOPICS = [
    "a night train journey through mountains", "how vaccines work", "a chef preparing for the busiest night of the year",
    "why the sky changes color at sunset", "a librarian discovering a hidden room", "how compound interest works",
    "a gardener and an unexpected frost", "what causes tides", "two strangers stuck in an elevator",
    "how noise-cancelling headphones work", "a ferry crossing in a storm", "the history of the printing press",
    "a detective interviewing an unreliable witness", "how bees communicate", "moving into a first apartment",
    "the water cycle", "a blacksmith forging a sword", "how GPS works", "a road trip taking a wrong turn",
    "why we dream", "a night-shift nurse's quiet moment", "how bridges stay up", "a chess match between old rivals",
    "what inflation means for savings", "a small town's harvest festival", "how the immune system remembers",
    "an astronaut's first spacewalk", "how refrigerators keep food cold", "a storm chaser's close call",
    "how compilers turn code into instructions", "a potter glazing her final batch", "why leaves change color",
    "a job interview that goes surprisingly well", "how electric cars regain energy when braking",
    "a ghost who haunts a bookstore", "how the internet routes a packet", "a family recipe passed down",
    "what black holes do to time", "a hiker lost in fog", "how batteries store energy",
]
PROSE_VARIANTS = [
    "{T}. Write about 350 words in your own voice, as a warm, knowledgeable storyteller.",
    "Write about {t} for a curious adult reader, around 350 words, with concrete detail and a confident, natural tone.",
]


def prompts_for(items, variants, n):
    out = [v.format(t=t, T=t[0].upper() + t[1:]) for t in items for v in variants]
    return out[:n]


def generate(prompts, label):
    arrays = []
    for i, p in enumerate(prompts):
        body = {"model": MID, "messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 1.0,
                "top_p": 0.95, "logprobs": True, "top_logprobs": 1, "chat_template_kwargs": {"thinking": False}}
        s, r = post("/v1/chat/completions", body)
        if s != 200:
            raise SystemExit(f"{label} request {i} failed: {s} {r}")
        ch, u = r["choices"][0], r["usage"]
        a = routing(ch)
        rows, prompt, done = a.shape[0], u["prompt_tokens"], u["completion_tokens"]
        if rows not in (prompt, prompt + done - 1, prompt + done):
            print(f"  WARNING {label} {i}: rows={rows} prompt={prompt} completion={done}", flush=True)
        a = a[prompt:]
        if a.shape[0]:
            arrays.append(a)
        if i % 10 == 0 or i == len(prompts) - 1:
            print(f"  {label} {i + 1}/{len(prompts)} routed tokens so far {sum(x.shape[0] for x in arrays)}", flush=True)
    return arrays


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def forced_chunks():
    groups = {
        "forced_code": sorted(p for pat in ("asyncio", "collections", "email", "json", "logging", "unittest", "http", "importlib")
                              for p in glob.glob(f"/usr/lib/python3.12/{pat}/*.py") if os.path.getsize(p) > 12000),
        "forced_tech": sorted(glob.glob("/opt/1cat/specforge-src/**/*.md", recursive=True) +
                              glob.glob("/opt/1cat/specforge-src/README.md") +
                              glob.glob("/opt/1cat/pli-engine/amply1214/RUNNING.md") +
                              glob.glob("/opt/1cat/pli-engine/uplift1017/RUNNING.md") +
                              glob.glob("/opt/1cat/pli-engine/uplift1017/CHANGELOG.md")),
        "forced_legal": [f"/usr/share/common-licenses/{n}" for n in ("Apache-2.0", "MPL-2.0", "LGPL-3.0", "GFDL-1.3", "Artistic")],
    }
    out = {}
    for name, files in groups.items():
        chunks, budget = [], 30000
        for p in files:
            if budget <= 0:
                break
            if not os.path.exists(p):
                continue
            text = read(p)[1200:1200 + 8000]
            if len(text) < 2000:
                continue
            chunks.append(text)
            budget -= len(text)
        out[name] = chunks
    return out


def teacher_force(chunks, label):
    arrays = []
    for i, text in enumerate(chunks):
        s, r = post("/v1/completions", {"model": MID, "prompt": text, "max_tokens": 1, "temperature": 0})
        if s != 200:
            raise SystemExit(f"{label} request {i} failed: {s} {r}")
        ch = r["choices"][0]
        a = routing(ch)[: r["usage"]["prompt_tokens"]]
        arrays.append(a)
    print(f"  {label}: {len(chunks)} passages, {sum(x.shape[0] for x in arrays)} routed tokens", flush=True)
    return arrays


def norm(c):
    return c / max(1, c.sum())


def main():
    parts, tokens, started = {}, {}, time.time()
    if "gen_code" in ONLY:
        parts["gen_code"], tokens["gen_code"] = tally_of(generate(prompts_for(CODE_TASKS, CODE_VARIANTS, N_GEN), "gen_code"))
    if "gen_prose" in ONLY:
        parts["gen_prose"], tokens["gen_prose"] = tally_of(generate(prompts_for(PROSE_TOPICS, PROSE_VARIANTS, N_GEN), "gen_prose"))
    if "forced" in ONLY:
        for name, chunks in forced_chunks().items():
            parts[name], tokens[name] = tally_of(teacher_force(chunks, name))
    for name, c in parts.items():
        assert int(c.sum()) == tokens[name] * K, (name, int(c.sum()), tokens[name])
    np.savez(f"{PREFIX}-parts.npz", **parts)
    forced = [c for n, c in parts.items() if n.startswith("forced")]
    groups = [parts[n] for n in ("gen_code", "gen_prose") if n in parts] + ([sum((norm(c) for c in forced), np.zeros((L, E))) / len(forced)] if forced else [])
    weighted = sum((norm(c) for c in groups), np.zeros((L, E))) / len(groups)
    counts = np.rint(weighted * SCALE).astype(np.int64)[None]
    meta = {"source": "own routing, equal weight: " + ", ".join(["generated code", "generated prose", "teacher-forced real text"]),
            "tokens": tokens, "scale_routed_tokens": SCALE, "date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            "engine": "hot_iq stock, placeholder tiers, enable_return_routed_experts"}
    np.savez(f"{PREFIX}.npz", phases=np.array(["teacher"]), counts=counts, meta=np.array(json.dumps(meta)))
    print(f"== saved {PREFIX}.npz and {PREFIX}-parts.npz in {time.time() - started:.0f}s")
    for name, c in parts.items():
        print(f"  {name:13s} tokens={tokens[name]:6d} distinct experts/layer={np.mean([(c[l] > 0).sum() for l in range(L)]):6.1f}")
    for share in (0.35, 0.50):
        covered = np.mean([np.sort(c[l])[::-1][: int(E * share)].sum() / max(1, c[l].sum()) for c in groups for l in range(L)])
        print(f"  top {int(share * E)} experts per layer cover {covered:.1%} of routes (mean over sources)")


if __name__ == "__main__":
    main()
