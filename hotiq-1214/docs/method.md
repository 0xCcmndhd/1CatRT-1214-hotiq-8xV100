# Method

## hot_iq

The model is DeepSeek-V4.1-Flash-1214: 763B parameters, 40 layers, 384 routed experts
per layer, Engram tables on layers 1 and 14. The stock quant is ISTA-DASLab's GSQ-RCO
IQ2_XXS GGUF (5 shards, 138.81 GB) plus the Engram IQ4_NL sidecar (110.6 GB).

hot_iq keeps the most-routed experts at exact MXFP4 4-bit as separate records and the
rest at IQ2_XXS in the GGUF:

1. **Routing tally.** A campaign on the stock model records which experts each layer
   routes to (`collect_tally.py`, `tally_campaign.py`, `tally_build.py`). The tally is
   a per-layer ranking of the 384 experts.
2. **Tier plan.** At boot the planner splits each stage's experts into hot (MXFP4
   records in HBM) and warm (IQ2_XXS) within the HBM budget. S2: stage 0 3,636 hot /
   4,044 warm; stage 1 2,386 hot / 5,294 warm.
3. **Records.** Each expert record is 4,874,240 bytes (w1, w3, w2); the w2 part is the
   last 1,740,800 bytes. A record file `L{NN}-r{r}.bin` holds 384 blocks in expert-id
   order. The stock records are built by `build_records_1214.py` from the base MXFP4
   checkpoint.

## The Unbound overlay

nokeep labs' 22.65 MB overlay is a rank-3 directional edit. It edits:

- 1,856 expert `w2` tensors: 64 experts in each of layers 10–38;
- 22 attention `wo_b` tensors;
- 29 shared-expert `w2` tensors;
- 62 F32 router biases: 31 layers × 2 (`exp_probs_b.bias` and `exp_probs_b_vl.bias`).

Layer 8 has zero scales and is not edited. The overlay itself is a rank-3 edit: per
layer a basis `B` (3×5120), scales `s_attn` / `s_routed` / `s_shared` (3 each), the
64-expert selection, the gate-bias delta, and the `wob` / `sh` U/V factors.

S2 applies it in three places:

1. **Expert records** (`rebuild_records_unbound.py`): 116 files rebuilt (w2 of the 64
   edited experts in each of layers 10–38 re-encoded from the edited checkpoint); 44
   files hard-linked to the stock records.
2. **Dense patch** (`patch_unbound_s2.py --dense-only`): 113 tensor groups in the
   GGUF shard copy (869.7 MB): 22 attention `wo_b` Q5_K (cos 0.9994), 29 shared-expert
   `w2` Q5_K (cos 0.9991–0.9994), 62 F32 router biases. 0 bytes differ outside the
   patched tensors.
3. **Tally** (`tally-real-unbound.npz`): the 1,856 edited experts pinned to the top of
   their layers.

## The Engram reader

The Engram tables come from ISTA-DASLab's IQ4_NL sidecar. The reader
(`model_executor/layers/deepseek_v41_engram_io.py`) accepts both layouts:

- the older two-tensor file: `blk.1.engram_embd.weight` (256×384,006,168) and
  `blk.14.engram_embd.weight` (256×384,016,682);
- the current single-tensor file: `per_layer_token_embd.weight` (256×768,022,850),
  split at row 384,006,168.

The payloads are byte-identical; only the header differs (192 vs 320 bytes). The
split constants are checked against the tensor's total; a wrong total is rejected.

## The delta overlay

`hotiq-1214/` is the part that is ours: 12 files (6 modified, 6 new stubs/shims):

- `transformers_utils/gguf_files.py`: Engram shim for the llama.cpp-layout GGUF (fix 16);
- `v1/outputs.py`: `v41_multi_seq_drafts` field (fix 17);
- `models/deepseek_v41/norm.py`: `short_rms_max_rows()` returns 6;
- `models/deepseek_v41/attention_ops.py`: `v41k23.load()` before `gather_hot`;
- `models/deepseek_v41/kv_store.py`: `direct_decode` property on `V41PackedKV`;
- `model_executor/layers/deepseek_v41_engram_io.py`: merged Engram layout;
- six stubs/shims for unpublished `f20d155` modules: `engram_gather.py`,
  `group_step.py`, `handoff_release.py`, `lookup_drafts.py`, `multi_rows.py`,
  `v1/worker/gpu/v41_group_graphs.py`.

## Boot-to-boot nondeterminism

The engine uses atomic-add allreduce, so the reduction order differs between
processes. Two captures from the same server process are bit-identical; two fresh
boots differ slightly (PPL within 0.2%, top-1 agreement 94.1–99.6%).

## The reconstruction

How the tree relates to the public upstream (what reproduces exactly and what does
not) is in `reconstruction.md`.
