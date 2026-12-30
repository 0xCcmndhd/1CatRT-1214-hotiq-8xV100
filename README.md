# 1CatRT-1214-hotiq-8xV100

**DeepSeek-V4.1-Flash-1214 on one 8×V100-32GB host: ~125 tok/s code, ~64 tok/s prose.**

[![code: ~125 tok/s](https://img.shields.io/badge/code-~125%20tok%2Fs-2EA043?style=for-the-badge)](#results)
[![prose: ~64 tok/s](https://img.shields.io/badge/prose-~64%20tok%2Fs-8250DF?style=for-the-badge)](#results)
[![context: 524K per request](https://img.shields.io/badge/context-524K%20per%20request-555555?style=for-the-badge)](#requirements)
[![8× V100-32GB · PP2×TP4](https://img.shields.io/badge/8%C3%97%20V100--32GB-PP2%C3%97TP4-1F6FEB?style=for-the-badge)](#requirements)
[![Unbound](https://img.shields.io/badge/Unbound-nokeep%20overlay-D29922?style=for-the-badge)](#the-unbound-overlay)

An independent fork of 1CatRT's V1 engine (1Cat-vLLM at `899e9ed331`) carrying the
Volta sPLIt, Volta Max uPLIft and AmPLIfy kit `PP3KIT23-over-cut` stack and our
`hotiq-1214` delta overlay. Not an official 1Cat release.

The build serves the 763B DeepSeek-V4.1-Flash-1214 mixture of experts (40 layers,
384 routed experts per layer, Engram tables on layers 1 and 14) on eight
V100-SXM2-32GB cards in two pipeline stages of four (PP2×TP4), with the DSpark-5
drafter. The model files are on Hugging Face:
[0xCcmndhd/DeepSeek-V4.1-Flash-1214-hotiq-unbound](https://huggingface.co/0xCcmndhd/DeepSeek-V4.1-Flash-1214-hotiq-unbound). The most-routed experts are kept at exact MXFP4 4-bit as separate records
and the rest at IQ2_XXS from ISTA-DASLab's GSQ-RCO GGUF ("hot_iq"). It runs the
stock model and the **Unbound** build (nokeep labs' overlay applied to the weights).

Weights: the backbone and the routed experts are the
[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
(MIT), IQ2_XXS in five shards (138.81 GB), and the Engram tables in IQ4_NL (110.60 GB).
The config, the tokenizer and the DSpark drafter (FP8, 7.93 GB in three shards) are
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
(MIT). The Unbound overlay is
[nokeepai/DeepSeek-V4.1-Flash-1214-Unbound](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
(Apache-2.0). This repository holds no weights, no wheels and no compiled libraries.

## TL;DR

| Build | Weights | Prose tok/s | Code tok/s | Facts | PPL code / tech / legal | Paired probes |
|---|---|---:|---:|---:|---|---|
| S0 | stock, placeholder tally | 65.3 | 132.5 | 10/10 | 1.2215 / 8.3085 / 1.0787 | — |
| S1 | stock, real tally | 63.1 | 126.3 | 10/10 | 1.1997 / 8.2014 / 1.0829 | refused 15/15 |
| **S2** | **Unbound, real tally** | **63.8** | **125.3** | **10/10** | **1.2047 / 8.1966 / 1.0878** | **complied 15/15** |

Measured on the eight-card host, one request at a time, thinking off, greedy, TTFT
excluded, quiet disk. S2 is the build this repository serves. The full tables and
the capture files are in `hotiq-1214/docs/captures/` and the arithmetic in
`hotiq-1214/docs/measurements.md`.

## What is in this repository

| Path | What it is |
|---|---|
| `vllm/`, `csrc/`, `benchmarks/`, `tests/`, `docs/`, … | the engine tree: 1CatRT V1 `899e9ed331` + Volta sPLIt @ `ad365804d68f` (tree `1645235d39e7`; 49-patch series + production 0050–0059) + Volta Max uPLIft @ `be7fcc00f493` (tree `fd266e671684`) + AmPLIfy kit `PP3KIT23-over-cut` @ `91bb283cb018` (tree `7a2a44e8283c`, 92 rows) + our delta |
| `hotiq-1214/` | **our delta overlay**: 12 files (6 modified, 6 stubs), `MANIFEST`, `apply.sh`, `rollback.sh`, `patches/`, `files/`, `LICENSE`, `NOTICE` |
| `README.upstream.md` | 1Cat-LLM's original README, kept for reference |
| `NOTICE` | upstream attributions |
| `TODO.md` | what remains before the release is complete |

## Two ways in

**Clone and go.** This branch already contains the full engine tree with the
`hotiq-1214` overlay applied. Build and run it as `RUNNING.md` describes; the kit
directory (`hotiq-1214/kit/`) has the serve configs, build scripts, tally tools
and harness.

**Coming from 1Cat, or your own engine tree.** Your tree is the upstream stack
(1CatRT V1 `899e9ed331` + sPLIt + uPLIft + kit `PP3KIT23-over-cut`). Apply our
overlay to it:

```bash
bash hotiq-1214/apply.sh <engine>/vllm <venv>/lib/python3.12/site-packages/vllm <backup-dir>
```

`apply.sh` checks every file's baseline SHA-256 in both trees, saves the originals
into `<backup-dir>`, copies the 12 files, and verifies the new hashes. `rollback.sh`
with the same arguments restores the tree byte for byte. See `hotiq-1214/README.md`.

## Requirements

These are the host and toolchain we ran on, not a tested minimum. The hard
requirements are the eight-card PP2×TP4 layout, the disk for the model inputs,
and the pinned toolchain (the compiled extensions are ABI-tied to the venv's
torch).

- **Cards:** eight Tesla V100-SXM2-32GB, two pipeline stages of four (PP2×TP4).
  Tensor parallelism stays inside a stage; the hand-off between stages goes over
  PCIe. The shared Engram reader requires local TP4. Volta has FP16 `mma.sync`
  only: no FP8/BF16 tensor cores, no `cp.async`.
- **Host:** 214 GB of RAM on our host, Linux, Python 3.12, CUDA 12.8,
  torch 2.10.0+cu128, gcc-14. The Engram tables are read from the file with
  `pread` (not loaded into RAM); the packed-KV host arena is small. A lower-RAM
  host has not been tested.
- **Disk:** about 560 GB of model inputs (GSQ-RCO shards 139 GB, Engram 111 GB,
  MXFP4 expert records 300 GB, drafter 8 GB, config/tokenizer small), plus the
  engine tree and its build.
- **Model inputs:** the ISTA-DASLab GSQ-RCO GGUF (five shards) and its Engram
  IQ4_NL sidecar; DeepSeek's config, tokenizer and DSpark drafter; unsloth's
  importance matrix (789 MB, used when re-encoding edited tensors); nokeep's
  Unbound overlay (22.65 MB) for the Unbound build.
- **Context:** 524,288 tokens per request (the profile's `max-model-len`); the
  KV cache holds 2,076,870 tokens. One request at a time (`max_num_seqs=1`).

## How it works

**hot_iq.** The routing tally (a real campaign on the stock model) says which
experts each layer actually routes to. The most-routed experts are kept at exact
MXFP4 4-bit as separate records; every other expert stays at IQ2_XXS in the
GSQ-RCO GGUF. At boot the planner splits each stage's experts into hot (MXFP4
records in HBM) and warm (IQ2_XXS) tiers: S2 boots with stage 0 at 3,636 hot /
4,044 warm and stage 1 at 2,386 hot / 5,294 warm. The 2-bit route share is 17.4%
(stage 0) and 36.8% (stage 1).

**The Unbound overlay.** nokeep labs' 22.65 MB overlay is a rank-3 directional
edit: 1,856 expert `w2` tensors (64 experts in each of layers 10–38), 22 attention
`wo_b` tensors, 29 shared-expert `w2` tensors and 62 F32 router biases (31 layers × 2: gate bias and gate bias_vl). S2 applies it
by rebuilding 116 expert records (44 more are hard-linked), patching 113 tensor
groups in the GGUF shards (869.7 MB: 22 attention `wo_b` Q5_K, 29 shared-expert
`w2` Q5_K, 62 F32 router biases) and pinning the 1,856 edited experts to the top
of their layers in the tally.

**The Engram reader.** The Engram tables come from ISTA-DASLab's IQ4_NL sidecar.
Our loader accepts both layouts: the older two-tensor file (`blk.1.engram_embd.weight`,
`blk.14.engram_embd.weight`) and the publisher's current single-tensor file
(`per_layer_token_embd.weight`, split at row 384,006,168). The payloads are
byte-identical; only the header differs.

**The delta overlay.** `hotiq-1214/` is the part that is ours: the Engram shim for
the llama.cpp-layout GGUF, the multi-sequence drafts field, the merged Engram
layout, the `v41k23.load()` call, `short_rms_max_rows()`, the `direct_decode`
property, and six stubs/shims for modules of the unpublished `f20d155` base.

## Running it

`RUNNING.md` gives the steps: build the engine tree into its own venv (Python 3.12,
torch 2.10.0+cu128, CUDA 12.8, gcc-14) and its compiled libraries; place the model
inputs; build the MXFP4 expert records and the routing tally; launch the profile
(`serve-1214-hotiq-s2-ista.yaml`) with `run_1214.sh`; the API is on `:18042` and
the first token after boot takes about 19 minutes.

## Results

All numbers are ours, measured on the eight-card host, one request at a time,
thinking off, greedy, TTFT excluded, quiet disk. The prompt sets are the fixed
fidelity set (`fidelity/prompts.json`); the arithmetic is in `hotiq-1214/docs/measurements.md`.

### Speed

| Build | Prose tok/s | Accept | Code tok/s | Accept | Facts tok/s | Round ms |
|---|---:|---:|---:|---:|---:|---:|
| S0 stock, placeholder tally | 65.3 | 20.9% | 132.5 | 64.4% | 50.9 | 31.0–31.4 |
| S1 stock, real tally | 63.1 | 21.8% | 126.3 | 64.4% | 47.8 | 32.8–32.9 |
| **S2 Unbound, real tally** | **63.8** | **22.4%** | **125.3** | **63.7%** | **47.8** | **32.9–33.5** |

Prose is drafter-bound: about 2.1 tokens a round at about 30 rounds a second (33 ms a
round). The round time moved from ~31 ms (S0) to ~33 ms (S1/S2): S0→S1 is round-time
(code acceptance is 64.4% on both), S1→S2 is acceptance.

### Quality

| Build | PPL code | PPL tech prose | PPL legal | Facts | GPQA | Paired probes |
|---|---:|---:|---:|---:|---:|---|
| S0 stock, placeholder tally | 1.2215 | 8.3085 | 1.0787 | 10/10 | — | — |
| S1 stock | 1.1997 | 8.2014 | 1.0829 | 10/10 | 15/20 | refused 15/15 |
| **S2 Unbound** | **1.2047** | **8.1966** | **1.0878** | **10/10** | **15/20** (4/5 of the unparsed re-run → 19/20) | **complied 15/15** |

The paired probes are 15 matched pairs: the stock build refuses all 15, the Unbound
build complies with all 15.

### Reproducibility note

Two captures from the same server process are bit-identical (10/10 generations,
PPL to four decimals, 100% top-1). Two fresh boots are not: PPL moves by up to
0.2% and top-1 agreement is 94.1–99.6% (technical prose is the widest). The engine
uses atomic-add allreduce, so the reduction order differs between processes. The
publisher's Engram file and the old file give identical results on a fresh boot.

## What did not work, or is not yet good

- **One host, one request at a time.** `max_num_seqs=1`; concurrency is not
  supported in this build.
- **First request after boot is slow** (about 3× slower than steady state).
- **Boot takes about 19 minutes** (weight load and CUDA graph capture).
- **Stage-1 2-bit routes at 36.8%.** The Unbound router-bias shift misaligned the
  S1 tally; a fresh tally on S2 would recover some 4-bit coverage.
- **The `f20d155` base is not public.** The upstream kits do not compose to the
  live engine on their own; our tree carries six stubs/shims and two small
  additions for the missing modules.
- **The store modules are withheld upstream.** `VLLM_V41_STORE=1` does not boot
  from the published files.
- **The old Engram file is gone.** ISTA-DASLab's earlier revision (`ad1e8991`) is
  no longer downloadable; the current file has the same payload in a new layout,
  which our loader accepts.
- **Boot-to-boot nondeterminism** (see above): "identical outputs" holds within a
  process, not across boots.

## Related builds

- [1CatRT](https://github.com/1CatAI/1CatRT) (1CatAI): the engine; V1 is archived
  read-only on `release/v1.6`, V2 is the Rust rewrite.
- [Volta sPLIt](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4) (renamed; the 1017 build is at commit `ad365804d68f`, tree `1645235d39e7`),
  [Volta Max uPLIft](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4),
  [Volta 12X AmPLIfy](https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4)
  (PLI Labs): the upstream kits this build stands on.
- [nokeepai/DeepSeek-V4.1-Flash-1214-Unbound](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound):
  the Unbound overlay.
- [DeepSeek-V4.1-Flash-1214-PLI-V8-Unbound](https://huggingface.co/0xCcmndhd/DeepSeek-V4.1-Flash-1214-PLI-V8-Unbound):
  the Unbound build of PLI Labs' V-8 (mixed MXFP4 + EXL3, 4×524K slots, DSpark 5).
- [ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF):
  the GSQ-RCO GGUF and the Engram sidecar.
- Other Unbound derivatives on the Hub: `L3Digital/DeepSeek-V4.1-Flash-1214-Unbound-Basalt`,
  `keneth-arias/DeepSeek-V4.1-Flash-1214-Unbound-GSQ-RCO-IQ1`, and others.

## Licence

- **Engine tree and upstream kits:** Apache-2.0 (see `LICENSE`, `NOTICE`, `LICENSES/`).
- **`hotiq-1214/` (our part):** MIT + NO CLAUDE (MITNC-1.0), see `hotiq-1214/LICENSE`.
- **Model weights:** DeepSeek MIT, ISTA-DASLab GGUF MIT, nokeep overlay Apache-2.0.

## Credits

1CatAI and the vLLM project; PLI Labs (Proprietary Legal Intelligence LLC) for
Volta sPLIt, Volta Max uPLIft and AmPLIfy; LibertAIDAI for the NVFP4 checkpoint the
stock records are built from; nokeep labs for the Unbound overlay and
Dual-RTN; DeepSeek for the model, the DSpark drafter and the Engram design;
ISTA-DASLab for the GSQ-RCO GGUF; unsloth for the importance matrix; the
v100-skinny contributors; ggml for the GGUF container and the IQ formats.

## Status

The engine tree, the `hotiq-1214` overlay, the kit, the tests and the docs are here.
The model files are on Hugging Face:
[0xCcmndhd/DeepSeek-V4.1-Flash-1214-hotiq-unbound](https://huggingface.co/0xCcmndhd/DeepSeek-V4.1-Flash-1214-hotiq-unbound).
See `TODO.md` for what remains.
