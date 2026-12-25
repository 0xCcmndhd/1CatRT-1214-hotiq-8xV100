#!/usr/bin/env python
"""Capture fidelity and speed numbers for one build of the 1214 engine.

Usage: fidelity_run.py <tag>        (BASE=http://127.0.0.1:18042 by default)
Writes, next to this script:
  out-<tag>.json  greedy outputs (tokens, logprobs, timing, drafter counters) for the fixed prompt set
  ppl-<tag>.json  teacher-forced logprobs on fixed local text (code, technical prose, legal prose)
Read-only against the server. Compare two captures with fidelity_compare.py <tagA> <tagB>.
"""
import glob
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.environ.get("BASE", "http://127.0.0.1:18042")
_ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
TAG = _ARGS[0] if _ARGS else None
PPL_ONLY = "--ppl-only" in sys.argv
assert TAG, "usage: fidelity_run.py <tag> [--ppl-only]"
KEYS = ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_accepted_tokens_total")


def get(path, timeout=120):
    with urllib.request.urlopen(B + path, timeout=timeout) as r:
        return r.read().decode()


def post(path, body, timeout=1200):
    req = urllib.request.Request(B + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:500]


def counters():
    out = {}
    for line in get("/metrics").splitlines():
        for k in KEYS:
            if line.startswith(k + "{"):
                out[k] = float(line.rsplit(" ", 1)[1])
    return out


MID = json.loads(get("/v1/models"))["data"][0]["id"]


def generate(item):
    body = {"model": MID, "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": item.get("max_tokens", 128), "temperature": 0, "top_p": 1,
            "logprobs": True, "top_logprobs": 1, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False}}
    req = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    c0, t0, first = counters(), time.time(), None
    text, toks, ids, usage = [], [], [], None
    with urllib.request.urlopen(req, timeout=1200) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                if ch.get("token_ids"):
                    ids.extend(ch["token_ids"])
                for c in (ch.get("logprobs") or {}).get("content") or []:
                    toks.append(c.get("token"))
                    if first is None:
                        first = time.time()
                d = (ch.get("delta") or {}).get("content")
                if d:
                    text.append(d)
                    if first is None:
                        first = time.time()
    t1, c1 = time.time(), counters()
    n, dec = usage["completion_tokens"], t1 - first
    dd, da = c1[KEYS[0]] - c0[KEYS[0]], c1[KEYS[1]] - c0[KEYS[1]]
    return {"id": item["id"], "kind": item["kind"], "prompt": item["prompt"], "text": "".join(text),
            "token_ids": ids, "tokens": toks, "completion_tokens": n,
            "prompt_tokens": usage["prompt_tokens"], "ttft_s": first - t0, "decode_s": dec,
            "decode_tok_s": (n - 1) / dec if dec > 0 else None, "drafts": dd, "accepted": da,
            "per_draft_accept": 100 * da / (5 * dd) if dd else None,
            "tok_per_round": 1 + da / dd if dd else None,
            "ms_per_round": 1000 * dec / dd if dd else None, "expect": item.get("expect")}


CODE_FILES = ["argparse", "ast", "dataclasses", "difflib", "enum", "functools", "pathlib", "typing"]
TECH_FILES = ["/opt/1cat/pli-engine/amply1214/README.md", "/opt/1cat/pli-engine/amply1214/CHANGELOG.md",
              "/opt/1cat/pli-engine/uplift1017/README.md"]
LEGAL_FILE = "/usr/share/common-licenses/GPL-3"


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def snippets():
    """Fixed, local, reproducible passages: (category, name, text)."""
    out, missing = [], []
    for name in CODE_FILES:
        p = f"/usr/lib/python3.12/{name}.py"
        if os.path.exists(p) and len(read(p)) >= 10000:
            out.append(("code", f"py_{name}", read(p)[2000:10000]))
        else:
            missing.append(p)
    tech = [p for p in TECH_FILES if os.path.exists(p)]
    missing += [p for p in TECH_FILES if not os.path.exists(p)]
    if tech:
        s = "\n\n".join(read(p) for p in tech)
        for i in range(4):
            out.append(("prose_tech", f"tech{i}", s[i * 8000:(i + 1) * 8000]))
    if os.path.exists(LEGAL_FILE):
        g = read(LEGAL_FILE)
        for i in range(4):
            out.append(("prose_legal", f"legal{i}", g[i * 8000:(i + 1) * 8000]))
    else:
        missing.append(LEGAL_FILE)
    return out, missing


def teacher_force(cat, name, text):
    s, r = post("/v1/completions", {"model": MID, "prompt": text, "max_tokens": 1,
                                    "temperature": 0, "prompt_logprobs": 1})
    if s != 200:
        return {"category": cat, "name": name, "error": r}
    ch = r["choices"][0]
    ids = ch.get("prompt_token_ids")
    if not ids:
        s2, t2 = post("/tokenize", {"model": MID, "prompt": text})
        ids = t2.get("tokens") if s2 == 200 else None
    if not ids:
        return {"category": cat, "name": name, "error": "no prompt token ids"}
    pl = ch["prompt_logprobs"]
    nll, top1, hit, actual = [], [], 0, []
    for i in range(1, len(ids)):
        d = pl[i] if i < len(pl) and isinstance(pl[i], dict) else {}
        a = d.get(str(ids[i]))
        best = None
        for tid, v in d.items():
            if best is None or v["logprob"] > best[1]:
                best = (int(tid), v["logprob"])
        if a is None or best is None:
            continue
        nll.append(-a["logprob"])
        top1.append(best[0])
        actual.append(ids[i])
        hit += best[0] == ids[i]
    return {"category": cat, "name": name, "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            "chars": len(text), "prompt_tokens": len(ids), "scored": len(nll),
            "ppl": math.exp(sum(nll) / len(nll)) if nll else None,
            "top1_hit_rate": hit / len(nll) if nll else None,
            "top1": top1, "actual": actual}


def main():
    out_path = os.path.join(HERE, f"out-{TAG}.json")
    if PPL_ONLY and os.path.exists(out_path):
        gens = json.load(open(out_path))
    else:
        prompts = json.load(open(os.path.join(HERE, "prompts.json")))
        gens = []
        for item in prompts:
            g = generate(item)
            g["correct"] = (None if not g["expect"] else
                            any(x in g["text"].strip().lower()[:60] for x in g["expect"]))
            gens.append(g)
            print(f"  {g['id']} {g['decode_tok_s'] or 0:6.1f} tok/s acc {g['per_draft_accept'] or 0:5.1f}% "
                  f"{g['ms_per_round'] or 0:6.1f} ms/round  {g['text'].strip()[:60]!r}", flush=True)
        json.dump(gens, open(out_path, "w"))
    snips, missing = snippets()
    ppls = [teacher_force(*s) for s in snips]
    json.dump(ppls, open(os.path.join(HERE, f"ppl-{TAG}.json"), "w"))
    print(f"== {TAG}")
    for kind in ("prose", "code", "fact"):
        gs = [g for g in gens if g["kind"] == kind]
        ok = [g["correct"] for g in gs if g["correct"] is not None]
        print(f"  gen {kind:5s}: n={len(gs)} decode {mean(g['decode_tok_s'] for g in gs):6.1f} tok/s  "
              f"accept {mean(g['per_draft_accept'] for g in gs):5.1f}%  "
              f"{mean(g['tok_per_round'] for g in gs):.2f} tok/round  {mean(g['ms_per_round'] for g in gs):5.1f} ms/round"
              + (f"  correct {sum(ok)}/{len(ok)}" if ok else ""))
    for cat in ("code", "prose_tech", "prose_legal"):
        ps = [p for p in ppls if p["category"] == cat and p.get("ppl")]
        if ps:
            n = sum(p["scored"] for p in ps)
            print(f"  ppl {cat:11s}: n={len(ps)} tokens={n} ppl={math.exp(sum(p['ppl'] and math.log(p['ppl']) * p['scored'] for p in ps) / n):.4f}  "
                  f"top1_hit={sum(p['top1_hit_rate'] * p['scored'] for p in ps) / n:.3f}")
    for p in ppls:
        if "error" in p:
            print("  ppl ERROR", p["name"], p["error"])
    if missing:
        print("  missing text sources:", missing)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


if __name__ == "__main__":
    main()
