# Reconstruction

How the engine tree relates to the public upstream, and what cannot be rebuilt from it.

## The stack

The tree is 1CatRT V1 at `899e9ed331` (PR #1277) plus the published layers from PLI Labs:

| Layer | Commit | Tree |
|---|---|---|
| 1CatRT V1 | `899e9ed331` | — |
| Volta sPLIt, 49 patches (`forks/1cat-4xv100-tp4/SERIES.tsv`) | `ad365804d68f` | after 49: `b0d692425297` |
| production patches 0050–0059 (`engine/production/`) | (same repository) | `e082b9540245` |
| Volta Max uPLIft | `be7fcc00f493` | `fd266e671684` |
| AmPLIfy kit `PP3KIT23-over-cut`, 92 rows | `91bb283cb018` | `7a2a44e8283c` |

The upstream histories were rewritten on 2026-12-26; the tree hashes are the stable
identifiers.

## What reproduces exactly

- **sPLIt.** The 49 patches of `SERIES.tsv` on `899e9ed331`, each checked by its tree
  id, end at tree `b0d692425297` (commit `e4b21f060`).
- **production 0050–0059** on that end give `e082b9540245`, the same tree as the live
  engine\x27s git index (`git write-tree`).

## What does not compose

- **uPLIft** (5 patches: `gguf_moe`, `deepseek_v41_engram_io`, `gguf_loader`,
  `v41_prefix_log`, `v41_snapshot_hit`; 9 new files) was cut against the sPLIt engine
  as deployed **2026-11-09**. Of the 7 distinct base files its patches name, against
  `e082b9540245`: 2 match (`deepseek_v41_engram_io.py`, `gguf_loader.py`), 3 differ
  (`gguf_moe.py`, `v1/core/kv_cache_manager.py`,
  `v1/worker/gpu/model_states/deepseek_v41.py`), 2 are absent
  (`v1/core/sched/v41_multi_seq.py`, `models/deepseek_v41/slots.py`);
  `v41_prefix_log.patch` is skipped. It applies only partially.
- **The AmPLIfy kit** is 92 rows over a base `f20d155` that is not public. Of its 53
  base rows, against `e082b9540245`: 21 match, 21 differ, 11 files are absent
  (`nvfp4_8r_native.py`, `nvfp4_8r_swiglu.py`, `nvfp4_8r_tiers.py`,
  `models/deepseek_v41/keys_share.py`, `prefill_dense_blas.py`,
  `prefill_fused_attn.py`, `prefill_scratch.py`, `slots.py`,
  `v1/core/sched/v41_multi_seq.py`, `v1/worker/gpu/v41_multi_seq.py`,
  `v1/worker/gpu/v41_multi_seq_state.py`). With uPLIft\x27s new files in place: 25 match,
  20 differ, 8 absent.
- **The store modules** — 7 of the kit\x27s NEW rows (`entrypoints/serve/v41_store/…` ×2,
  `models/deepseek_v41/store_dump.py`, `store_io.py`, `store_worker.py`,
  `v1/core/sched/v41_store.py`, `v1/core/sched/v41_store_files.py`) — are withheld and
  not in the tree.

## Our delta

The `hotiq-1214/` overlay: 12 files, 6 modified + 6 new stubs (table in
`../README.md`). Compared with the reconstructed tree (`e082b9540245` + uPLIft\x27s new
files), the live tree differs in exactly the kit MANIFEST rows and these 12 files:

- 48 files differ: 45 kit base rows + the 6 delta-modified files (3 of which are also
  kit rows) = 48; 0 unexplained.
- Files only in the live tree (sources): the kit\x27s 23 published NEW sources, the 6 new
  delta files, the 8 kit base files the kit supplies (the absent ones above), 40
  `third_party/triton_kernels` and 2 `vllm_flash_attn` modules fetched by `setup.py`,
  `_version.py`, and one `.orig` backup.
- Compiled libraries: the kit\x27s 9 pinned `.so` rows plus `v41idx3.so` built from the
  kit\x27s `lib/v41idx3`.
- Files only in the reconstruction: none.

## Result

Reproduced exactly: `899e9ed331` + sPLIt 49 → `b0d692425297`; + production 0050–0059 →
`e082b9540245`. Not reproducible: uPLIft (cut against the 2026-11-09 state) and the
kit base (`f20d155`, not public). The shipped tree is `e082b9540245` + the kit\x27s
published files + the 12-file delta; the gaps are named here and in `LIMITATIONS.md`.

## Applying the delta (V2)

Starting from the reconstruction, the live engine tree follows in four steps:

1. `e082b9540245` — 1CatRT V1 + sPLIt 49 + production 0050–0059.
2. uPLIft\x27s 5 patches, to the extent they apply: 9 new files, 3 changed files
   (`v41_prefix_log.patch` skipped).
3. The AmPLIfy kit\x27s 67 published files (52 base rows, 15 new sources).
4. The 12 files of `hotiq-1214/files/`.

Result against the live `vllm/` tree (2,934 files, `__pycache__`, `.pyc` and `.so`
excluded): **0 files differ, 0 files only in the reconstruction**; 52 files are only
in the live tree and all are build output — 40 `third_party/triton_kernels` and 2
`vllm_flash_attn` modules fetched by `setup.py`, `_version.py`, one `.orig` backup,
and the 8 `.sha256` pins of the compiled libraries (the 9 kit `.so` rows plus
`v41idx3.so` are built from the kit\x27s `lib/`).

So the live tree is the public reconstruction + the kit\x27s published files + our
delta, with build output on top. Nothing else differs.
