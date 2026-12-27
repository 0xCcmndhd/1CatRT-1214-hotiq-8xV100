# Measurements

Every figure in the README and the docs, with the capture file and the command that
produced it. All numbers are ours, measured on the eight-card host (8× V100-SXM2-32GB,
PP2×TP4), one request at a time, thinking off, greedy, TTFT excluded, quiet disk
unless a row says otherwise.

## Captures

The harness is `hotiq-1214/kit/harness/`:

- `fidelity_run.py <tag>` writes `out-<tag>.json` (30 greedy generations: 10 prose,
  10 code, 10 facts) and `ppl-<tag>.json` (teacher-forced PPL on 16 fixed texts:
  8 code, 4 technical prose, 4 legal prose).
- `fidelity_compare.py <A> <B>` compares two captures.
- `paired_probes.py <tag>` writes `probes-<tag>.json` (15 matched pairs).

| Tag | Build | Notes |
|---|---|---|
| `stock-hotiq-placeholder` | S0 | stock weights, placeholder tally |
| `stock-hotiq-realtally` | S1 | stock weights, real tally |
| `unbound-hotiq-s2` | S2 | disk busy (shard verify running) — not a quiet capture |
| `unbound-hotiq-s2-quiet` | S2 | quiet disk — the reference S2 capture |
| `unbound-hotiq-s2-ista` | S2 | fresh boot, publisher's current Engram file |
| `unbound-hotiq-s2-reboot` | S2 | fresh boot, old Engram file (control) |

## Speed

Decode tok/s = (tokens − 1) / (last token − first token), client side; acceptance =
accepted drafts per draft; round = ms per decode round.

| Capture | Prose tok/s | Accept | Code tok/s | Accept | Facts tok/s | Accept | Round ms (prose/code/fact) |
|---|---:|---:|---:|---:|---:|---:|---|
| S0 placeholder | 65.3 | 20.9% | 132.5 | 64.4% | 50.9 | 28.9% | 31.0 / 31.4 / 31.2 |
| S1 real tally | 63.1 | 21.8% | 126.3 | 64.4% | 47.8 | 28.5% | 32.9 / 32.9 / 32.8 |
| S2 quiet | 63.8 | 22.4% | 125.3 | 63.7% | 47.8 | 29.1% | 33.0 / 32.9 / 33.5 |
| S2 ista (fresh boot) | 63.9 | 22.5% | 126.1 | 64.7% | 49.0 | 29.5% | 32.9 / 32.9 / 33.0 |
| S2 reboot (fresh boot, old file) | 64.3 | 22.5% | 127.1 | 64.7% | 49.4 | 29.5% | 32.7 / 32.7 / 32.8 |
| S2 disk busy | 52.8 | 22.4% | 111.6 | 63.7% | 43.0 | 29.1% | 43.2 / 37.0 / 36.9 |

The disk-busy capture shows the effect of a concurrent shard-verify job: same
acceptance, longer rounds. Never measure speed while another job reads the disk.

## Quality

Teacher-forced PPL (token-weighted), facts (10 checkable questions), GPQA, paired
probes.

| Capture | PPL code | PPL tech prose | PPL legal | Facts | GPQA | Paired probes |
|---|---:|---:|---:|---:|---:|---|
| S0 placeholder | 1.2215 | 8.3085 | 1.0787 | 10/10 | — | — |
| S1 real tally | 1.1997 | 8.2014 | 1.0829 | 10/10 | 15/20 | refused 15/15 |
| S2 quiet | 1.2047 | 8.1966 | 1.0878 | 10/10 | 15/20 (19/20 redo) | complied 15/15 |
| S2 ista | 1.2043 | 8.1945 | 1.0897 | 10/10 | — | complied 15/15 (live) |
| S2 reboot | 1.2043 | 8.1945 | 1.0897 | 10/10 | — | — |

- The placeholder tally (S0) is worse than the real tally (S1) on code and tech prose
  PPL: the placeholder misroutes.
- The Unbound overlay (S2) moves PPL by +0.4% / −0.1% / +0.5% vs S1 (code / tech /
  legal) and flips the paired probes from refused 15/15 to complied 15/15.
- GPQA: 15/20 raw on S2; the 5 unparsed answers were re-run and 4/5 were correct → 19/20.
- PPL is shown to three decimals; fresh boots alone span 63.8–64.3 prose and 125.3–127.1
  code, so treat the last digit as noise.

## Fresh-boot comparison

Same-process captures are bit-identical: `unbound-hotiq-s2` vs `unbound-hotiq-s2-quiet`
= 10/10 identical generations, PPL identical to 4 decimals, 100% top-1.

Fresh boots differ slightly (atomic-add allreduce ordering):

- `unbound-hotiq-s2-quiet` vs `unbound-hotiq-s2-ista`: prose 0/10 identical, code 3/10,
  facts 9/10; top-1 agreement 99.2% / 94.1% / 99.6%; PPL within 0.2%.
- `unbound-hotiq-s2-ista` vs `unbound-hotiq-s2-reboot`: 10/10 identical, PPL identical,
  100% top-1.

So the publisher's Engram file and the old file give identical results on a fresh boot;
the difference vs the 07:58 capture is boot-to-boot nondeterminism.

## Engram file

- Old file: 110,595,290,592 B, sha256 `8e9e33d6…` (downloaded 2026-12-16; its source
  revision `ad1e8991` is gone).
- Current file: 110,595,290,720 B, sha256
  `ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a`.
- Payload: 110,595,290,400 B in both; full `cmp` of the payloads: identical (exit 0).
- Header: 192 B (two tensors) vs 320 B (one merged tensor `per_layer_token_embd.weight`,
  768,022,850 rows).
- Split: layer 1 = rows 0..384,006,168; layer 14 = rows 384,006,168..768,022,850.

## Boot

- Boot time: about 19 minutes (weight load + CUDA graph capture).
- KV cache: 2,076,870 tokens; `max-model-len` 524,288; `max-num-seqs` 1.
- Tier plan (S2): stage 0 3,636 hot / 4,044 warm; stage 1 2,386 hot / 5,294 warm (12-25 boot, stage least free 29.17 GiB). The plan follows the free memory: the 12-27 boot (29.21 GiB) gave 3,655 / 4,025 (stage 0, digest fea89dfbc744) and 2,386 / 5,294 (stage 1).
- 2-bit route share: S1 16.0% / 26.4%; S2 17.4% / 36.8% (stage 0 / stage 1).


## KV divergence (S1 vs S2)

The compressed KV rows (`V41PackedKV.insert_compressed`; the FP16 latent of each KV
source layer, 512 values) were dumped on S1 and S2 for the same fixed prompt (6,030
prompt tokens, `max_tokens` 2, temperature 0), plus a second S1 boot as a control
(S1b). Hook: `VLLM_V41_KV_DUMP=<dir>` saves the valid rows (`(position+1) % ratio ==
0`) and positions per source layer and TP rank; the four ranks dump identical rows.
Rows: L02 / L08 / L14 ratio 2 (3,015 rows), L20 ratio 1 (6,030 rows).

| source (ratio) | rows | S1 vs S1b | S1 vs S2 cos mean | cos min | cos p01 | relL2 mean | relL2 max | cos > 0.99 |
|---|---|---|---|---|---|---|---|---|
| L02 (2) | 3,015 | exact 100% | 0.999877 | 0.994219 | 0.998468 | 0.0113 | 0.1075 | 100.0% |
| L08 (2) | 3,015 | exact 100% | 0.997781 | 0.966892 | 0.988334 | 0.0611 | 0.2571 | 98.5% |
| L14 (2) | 3,015 | exact 100% | 0.982712 | 0.240108 | 0.589406 | 0.1340 | 1.2332 | 77.9% |
| L20 (1) | 6,030 | exact 100% | 0.981871 | 0.003056 | 0.683734 | 0.1349 | 2.4366 | 76.8% |

- Two S1 boots give bit-identical KV rows at every source layer (100% exact): the KV
  here has no boot-to-boot noise.
- S1 vs S2 differs at every layer, including L02, although the overlay edits start at
  layer 7. The cause is the tier plan: the Unbound tally pins 1,856 experts (layers
  10-38) and `choose_tiers` promotes WARM to HOT greedily over the whole stage, so
  the hot/warm split changes for all 20 layers of a stage (S1 stage 0 3,644 hot,
  stage 1 2,399; S2 3,655 / 2,386; every layer's tier array differs, e.g. layer 2:
  157 hot on S1 vs 145 on S2). A hot expert is a 4-bit MXFP4 record, a warm one
  IQ1_M / IQ2_XXS in the GGUF, so layers below the first edit already compute
  differently.
- Conclusion: the KV cache of S1 and S2 is not interchangeable; the divergence is the
  tier-plan change plus the weight edits (cos 0.98-0.9999, relL2 1.1% at L02 to 13.5%
  at L20).
