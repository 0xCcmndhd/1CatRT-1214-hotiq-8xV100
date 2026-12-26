# hotiq-1214 — the delta overlay

This directory is the part of the release that is ours: the changes that turn the
upstream engine stack into the engine that serves DeepSeek-V4.1-Flash-1214 hot_iq on
one 8×V100-32GB host.

The upstream stack is: 1CatRT V1 at commit `899e9ed331` + Volta sPLIt (49-patch series
and production patches 0050–0059) + Volta Max uPLIft (5 patches and 9 new files) +
AmPLIfy kit `PP3KIT23-over-cut`.

## Two ways in

**You cloned this repository and want to run it.** The branch you are on already
contains the full engine tree with this overlay applied. You do not need `apply.sh`
or `rollback.sh`. Go to `RUNNING.md`.

**You come from 1Cat, or already have your own engine tree.** Your tree is the
upstream stack above. Apply this overlay to it:

```bash
bash hotiq-1214/apply.sh <engine>/vllm <venv>/lib/python3.12/site-packages/vllm <backup-dir>
```

`apply.sh` checks every file's baseline SHA-256 in both trees, saves the originals
into `<backup-dir>`, copies the 12 files in `files/`, and verifies the new hashes.
`rollback.sh` with the same arguments restores the tree byte for byte.

## What is in the overlay

| # | File | Change |
|---|---|---|
| 0001 | `transformers_utils/gguf_files.py` | Engram shim for the llama.cpp-layout GGUF (fix 16) |
| 0002 | `v1/outputs.py` | `v41_multi_seq_drafts` field (fix 17) |
| 0003 | `models/deepseek_v41/norm.py` | `short_rms_max_rows()` returns 6 |
| 0004 | `models/deepseek_v41/attention_ops.py` | `v41k23.load()` before `gather_hot` |
| 0005 | `models/deepseek_v41/kv_store.py` | `direct_decode` property on `V41PackedKV` |
| 0006 | `model_executor/layers/deepseek_v41_engram_io.py` | merged Engram layout (ISTA-DASLab's current sidecar) |
| 0007 | `models/deepseek_v41/engram_gather.py` | shim for the unpublished `f20d155` module |
| 0008 | `models/deepseek_v41/group_step.py` | stub for the unpublished `f20d155` module |
| 0009 | `models/deepseek_v41/handoff_release.py` | stub for the unpublished `f20d155` module |
| 0010 | `models/deepseek_v41/lookup_drafts.py` | stub for the unpublished `f20d155` module |
| 0011 | `models/deepseek_v41/multi_rows.py` | stub for the unpublished `f20d155` module |
| 0012 | `v1/worker/gpu/v41_group_graphs.py` | stub for the unpublished `f20d155` module |

`MANIFEST` lists the baseline and new SHA-256 of every file. `patches/` holds the
same changes as unified diffs (`patch -p1` from the engine root).

## Baseline note

`models/deepseek_v41/kv_store.py`: the kit's own version of this file is withheld
upstream, so our baseline is the kit's base (`7e0fabdf6518…`). If your tree carries
the kit's withheld version, add the `direct_decode` property by hand; it is five
lines, see `patches/0005-kv-store-direct-decode.patch`.

## Licence

The engine tree and the upstream kits are Apache-2.0. Patches 0001–0006 modify
upstream Apache-2.0 files: those files remain Apache-2.0 and each carries an in-file
change notice. Patches 0007–0012 are new files of ours, and the scripts in this
directory are ours; they are offered under MIT + NO CLAUDE (MITNC-1.0); see `LICENSE`
and `NOTICE`.
