# Release TODO: DeepSeek-V4.1-Flash-1214 hot_iq (stock + Unbound) on 8 x V100-32GB

Status as of 2026-12-26. Done items are kept for the record.

## 0. Decisions (settled)

- [x] GitHub: `0xCcmndhd`, fork `1CatRT-1214-hotiq-8xV100` of `1CatAI/1CatRT` (V1 line, commit `899e9ed331`).
- [x] Hugging Face: `0xCcmndhd/DeepSeek-V4.1-Flash-1214-hotiq-unbound` (190 files, 571.43 GB).
- [x] Licence: engine and upstream kits Apache-2.0; our part (`hotiq-1214/`) MIT + NO CLAUDE (MITNC-1.0).
- [x] Headline: Unbound leads; stock hot_iq is the base.
- [x] Fork default branch: `v100-1214-hotiq` (the front page).
- [x] Handle and profile bio: intended (confirmed 2026-12-26).

## 1. Track A: the engine and kit (GitHub)

- [x] A0 Starting point.
- [x] A1 Reconstruct the upstream stack in scratch: sPLIt reproduces exactly; uPLIft and kit 23 do not compose (their base `f20d155` is not public); our delta identified: 12 engine files.
- [x] A2 Delta overlay: `hotiq-1214/` (MANIFEST, apply.sh, rollback.sh, patches/, files/), self-tested.
- [ ] A3 Document the kit files that differ from the published kit (`engram_io`, `attention_ops`, `kv_store` = ours; rebuilt libraries; withheld store modules).
- [x] A4 Build: venv lockfile (in kit), compiled extensions rebuilt from the tree — walked 2026-12-26 in `/opt/1cat/a4-walk`: clone, AmPLIfy `91bb283`, venv, wheel (286 MB), v41idx/v41pidx/v41k/v41prefmoe, 10 kit libs, copy, import check 12/12, digest checks pass.
- [x] A5 Stock hot_iq: record builder, profile templates, launch script, tally method (scripts in `kit/`; docs written).
- [x] A6 Unbound overlay: dense patcher, expert-record rebuild, verification scripts (scripts in `kit/`; docs written).
- [x] A7 Harness: fidelity run/compare, paired compliance probes, tally campaign and build (in `kit/`).
- [x] A8 `tests/` and Makefile: `make test`, `make check`.
- [x] A9 `.github/`: CI workflow `hotiq-1214.yml` (green).
- [x] A10 Fork, push the branch, README at the top, default branch.

## 2. Track B: the model (Hugging Face)

- [x] B1 Contents: patched GGUF shards (139 GB), MXFP4 expert records (300 GB), Engram (110.6 GB), drafter (7.9 GB), imatrix, overlay, delta, tally, tokenizer/config — uploaded to `0xCcmndhd/DeepSeek-V4.1-Flash-1214-hotiq-unbound` (190 files, 571.43 GB).
- [x] B2 Verify the publisher's current Engram file works: loader change (merged layout), boot test, live server on it.
- [x] B3 `delta/`: `dense.safetensors` (870 MB, 113 tensors), `experts.safetensors` (12.9 GB, 7,424 tensors), `apply_delta.py` (check/apply/verify), tallies.
- [x] B4 Model card (README.md, nokeep/unsloth structure).
- [x] B5 `SHA256SUMS.txt` (342 entries), upload, Hub LFS sha256 verified for all 175 repo files.

## 3. Documentation set

- [x] `README.md` (front page, house style).
- [x] `RUNNING.md`, `hotiq-1214/docs/measurements.md`, `method.md`, `architecture.md`, `quality.md`, `speed.md`, `history.md`, `CHANGELOG.md`, `CREDITS.md`, `LICENSES/`, `SECURITY.md`, `CONTRIBUTING.md`, `NOT-YET-PUBLISHED.md`, `LIMITATIONS.md`.
- [x] Capture files (the receipts) in `hotiq-1214/docs/captures/`.

## 4. Verification

- [x] V1 The reconstruction diff is clean and our delta is fully explained: `hotiq-1214/docs/reconstruction.md` (sPLIt 49 → `b0d692425297`; + 0050–0059 → `e082b9540245`; uPLIft partial; kit base `f20d155` not public; 48 differing files = kit rows + the 12 delta files, 0 unexplained).
- [x] V2 Applying our delta to the reconstructed upstream gives a tree identical to the live engine: `e082b9540245` + uPLIft partial + the kit's 67 published files + the 12 delta files → 0 differing files vs live (2,934 files); 52 build-output files only in live (40 triton_kernels, 2 vllm_flash_attn, `_version.py`, 1 `.orig`, 8 `.sha256` pins). See `reconstruction.md`.
- [x] V3 A fresh record build from stock reproduces our records: the published `build_records_1214.py`, run from the repo copy against the LibertAIDAI checkpoint, reproduces layer 0 bit-for-bit (4 files, sha256 match against the 2026-12-24 stock records; 2026-12-26). The 40-layer build was done once on 2026-12-24; the full rerun was not repeated.
- [x] V4 Uploaded files verify by checksum: Hub LFS sha256 matches SHA256SUMS for all 175 repo files (server-side), AND a full re-download to the tank verifies: 191/191 files pulled (571 GB, 2026-12-26, `/opt/model-tank/ct105/v4-hub-pull`), `sha256sum -c` on the 177 SHA256SUMS entries: 177 OK, 0 FAILED.
- [x] V5 Secrets scan of the whole tree (`make check`).

## 5. Audit follow-ups (2026-12-26)

- [x] `apply_delta.py`: default copies the stock files; `--in-place` explicit; synthetic test.
- [x] `check_secrets.sh`: host names removed; history rewritten and force-pushed.
- [x] Issues and private vulnerability reporting enabled; root `SECURITY.md` ours; vLLM `FUNDING.yml` removed.
- [x] Upstream pins: sPLIt `ad365804d68f` (tree `1645235d39e7`), uPLIft `be7fcc00f493` (tree `fd266e671684`), AmPLIfy `91bb283cb018` (tree `7a2a44e8283c`, 92 rows); renamed sPLIt link; upstream histories rewritten 2026-12-26, tree hashes are the stable ids.
- [x] `RUNNING.md`: `ENGINE_HOME` layout, AmPLIfy clone at `91bb283`, 127.0.0.1 profile note.
- [x] Doc drift: 62 F32 router biases, 30 rounds/s, round time S0→S1, S0 speed row, redo wording, PPL precision, captures published, card verify step.
- [x] Licence/credit: overlay licence split, in-file change notices, PLI and LibertAIDAI credits, `LICENSE-DeepSeek`, SHA256SUMS additions.
- [x] Smaller: `test_config.py` relaxed, profiles bind 127.0.0.1, `run_1214.sh` state dir, build script paths env-overridable.
- [x] Walk the clone-and-go path: A4 done 2026-12-26 (`/opt/1cat/a4-walk`); V2/V3 remain.
- [x] A4 findings, fixed in `RUNNING.md`: build deps (patchelf is not in `requirements-venv.txt`) and venv bin on PATH for `setup.py`; `mkdir -p benchmarks/deepseek_v41/v41k/build`; copy the 10 kit libs into both trees at the MANIFEST paths; **the `.sha256` pins are path-dependent** (the build embeds the venv include paths) so a build from another `ENGINE_HOME` raises a digest mismatch at load — rewrite the pins after building.
- [x] KV divergence measured 2026-12-27 (dump hook `VLLM_V41_KV_DUMP` in `kv_store.py`, S1 vs S2, 6,030-token prompt, S1b control): control exact; S1 vs S2 cos 0.9999 (L02) / 0.9978 (L08) / 0.9827 (L14) / 0.9819 (L20), relL2 1.1% / 6.1% / 13.4% / 13.5%; L02 differs because the tier plan differs (stage-wide greedy, pinned tally) — see `docs/measurements.md`.
- [ ] Stock-records repository (option B, 300 GB) for the delta route.
- [ ] Dead code in `patch_unbound_s2.py` and `rebuild_records_unbound.py`.
- [ ] Rotate the GitHub PAT and the no-expiry HF token.
- [ ] Restart opencode, Hermes and pi for the new model id.
- [ ] Old Engram file (110.6 GB) can be deleted later if space is needed.
