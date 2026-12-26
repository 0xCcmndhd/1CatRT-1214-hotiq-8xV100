# hotiq-1214/kit — the scripts and configs

The scripts that build and serve the hot_iq splice, as we ran them on the eight-card
host. Paths default to the layout we used (`/opt/1cat/...`); override `ENGINE_HOME`
and the other variables at the top of each script for your own layout.

| Path | What it does |
|---|---|
| `serve/env.sh` | engine environment: PYTHONPATH, caches, the vllm import check |
| `serve/rec.env` | the production switch set (32 keys) |
| `serve/run_1214.sh` | start script: `PROFILE=<yaml> bash run_1214.sh <name>` |
| `serve/serve-1214-hotiq-s2-ista.yaml` | the S2 (Unbound) profile, with the publisher's current Engram file |
| `serve/serve-1214-hotiq-s1.yaml` | S1: stock weights, real routing tally |
| `serve/serve-1214-hotiq-s0.yaml` | S0: stock weights, placeholder tally |
| `build/build_kitlibs.sh` | builds the ten kit libraries from the AmPLIfy kit's `lib/` |
| `build/build_records_1214.py` | stock hot_iq: MXFP4 expert records from the base checkpoint |
| `build/rebuild_records_unbound.py` | Unbound: rebuild the edited expert records (w2 of 64 experts in layers 10–38) |
| `build/patch_unbound_s2.py` | Unbound: dense patch of the GGUF shards (attention wo_b, shared-expert w2, router biases) |
| `build/verify_shard_copy.py` | verify the patched shard copy against the source |
| `build/apply_delta.py` | check / apply / verify the Unbound delta (safetensors) against the stock files |
| `tally/collect_tally.py`, `tally_campaign.py`, `tally_build.py` | the routing tally: collect stats, campaign, build the planner tally |
| `tally/tally-real-20261225.npz` | S1's real routing tally (stock) |
| `tally/tally-placeholder.npz` | S0's placeholder tally |
| `harness/fidelity_run.py`, `fidelity_compare.py`, `paired_probes.py`, `prompts.json` | the fidelity and compliance harness |
| `requirements-venv.txt` | the venv pins (from Volta sPLIt) |

`run_1214.sh` sets `VLLM_V41_PREFILL_IQ_TILES` and `VLLM_V41_PREFILL_IQ_GRID` after
`rec.env`; they override the `rec.env` values.

The serve profiles, `env.sh`, `run_1214.sh` and `rollback.sh` derive from PLI's
Volta sPLIt / AmPLIfy configs and scripts (Apache-2.0, Copyright 2026 Proprietary
Legal Intelligence LLC); our changes are marked.

The model inputs and the build order are in `RUNNING.md`.
