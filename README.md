# 1CatRT-1214-hotiq-8xV100

**DeepSeek-V4.1-Flash-1214 on one 8×V100-32GB host: ~125 tok/s code, ~64 tok/s prose.**

An independent fork of 1CatRT's V1 engine (1Cat-vLLM at `899e9ed331`) carrying the
Volta sPLIt, Volta Max uPLIft and AmPLIfy kit `PP3KIT23-over-cut` stack and our
`hotiq-1214` delta overlay. Not an official 1Cat release.

The build serves the 763B DeepSeek-V4.1-Flash-1214 MoE with the most-routed experts
kept at exact MXFP4 4-bit and the rest at IQ2_XXS ("hot_iq"), PP2×TP4 across eight
V100-32GB cards, with the DSpark-5 drafter. It runs the stock model and the
**Unbound** build (nokeep labs' overlay, applied to the weights).

## Two ways in

- **Clone and go.** This branch already contains the full engine tree with the
  `hotiq-1214` overlay applied. Build and run it as `RUNNING.md` describes.
- **Coming from 1Cat, or your own engine tree.** Apply `hotiq-1214/` to your tree:
  `bash hotiq-1214/apply.sh <engine>/vllm <venv>/lib/python3.12/site-packages/vllm <backup-dir>`.
  See `hotiq-1214/README.md`.

## What is in this tree

| | |
|---|---|
| Engine | 1CatRT V1 `899e9ed331` + Volta sPLIt (49-patch series + production 0050–0059) + Volta Max uPLIft + AmPLIfy kit `PP3KIT23-over-cut` |
| Our delta | `hotiq-1214/` — 12 files (6 modified, 6 stubs), `MANIFEST`, `apply.sh`, `rollback.sh`, `patches/` |
| Model inputs | ISTA-DASLab GSQ-RCO IQ2_XXS GGUF (5 shards) + Engram IQ4_NL sidecar; DeepSeek config, tokenizer and DSpark drafter; unsloth imatrix; nokeep Unbound overlay |
| Measured (S2, Unbound) | prose 63.8 tok/s, code 125.3 tok/s, facts 10/10, PPL 1.2047 / 8.1966 / 1.0878; paired probes 15/15 complied (stock 15/15 refused) |

## Status

Work in progress: the engine tree and the `hotiq-1214` overlay are here. The running
guide, measurements, model card and the Hugging Face model repository are being
written. See `hotiq-1214/README.md` for the overlay and `TODO.md` for what remains.

## Licence

- Engine tree and upstream kits: Apache-2.0 (see `LICENSE`, `NOTICE`, `LICENSES/`).
- `hotiq-1214/` (our part): MIT + NO CLAUDE (MITNC-1.0), see `hotiq-1214/LICENSE`.
- Model weights: DeepSeek MIT, ISTA-DASLab GGUF MIT, nokeep overlay Apache-2.0.

## Credits

1CatAI and the vLLM project; Proprietary Legal Intelligence LLC (Volta sPLIt, Volta
Max uPLIft, AmPLIfy); nokeep labs (Unbound overlay, Dual-RTN); DeepSeek;
ISTA-DASLab (GSQ-RCO); unsloth (imatrix); v100-skinny contributors.
