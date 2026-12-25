# Release TODO: DeepSeek-V4.1-Flash-1214 hot_iq (stock + Unbound) on 8 x V100-32GB

Status as of 2026-12-25. Done items are kept for the record.

## 0. Decisions (settled)

- [x] GitHub: `0xCcmndhd`, fork `1CatRT-1214-hotiq-8xV100` of `1CatAI/1CatRT` (V1 line, commit `899e9ed331`).
- [x] Hugging Face: `0xCcmndhd`, repo `DeepSeek-V4.1-Flash-1214-hotiq-unbound` (to be created).
- [x] Licence: engine and upstream kits Apache-2.0; our part (`hotiq-1214/`) MIT + NO CLAUDE (MITNC-1.0).
- [x] Headline: Unbound leads; stock hot_iq is the base.
- [x] Fork default branch: `v100-1214-hotiq` (the front page).

## 1. Track A: the engine and kit (GitHub)

- [x] A0 Starting point: TODO, `.gitignore`, README stub.
- [x] A1 Reconstruct the upstream stack in scratch: sPLIt reproduces exactly; uPLIft and kit 23 do not compose (their base `f20d155` is not public); our delta identified: 12 engine files.
- [x] A2 Delta overlay: `hotiq-1214/` (MANIFEST, apply.sh, rollback.sh, patches/, files/), self-tested.
- [ ] A3 Document the kit files that differ from the published kit (`engram_io`, `attention_ops`, `kv_store` = ours; rebuilt libraries; withheld store modules).
- [ ] A4 Build: venv lockfile, compiled extensions, the kit libraries (`build_kitlibs.sh` without host paths).
- [ ] A5 Stock hot_iq: record builder, profile templates, launch script, tally method.
- [ ] A6 Unbound overlay: dense patcher, expert-record rebuild, verification scripts.
- [ ] A7 Harness: fidelity run/compare, paired compliance probes, tally campaign and build.
- [ ] A8 `tests/` and Makefile: `make test`, `make check`.
- [ ] A9 `.github/`: templates, CI.
- [x] A10 Fork, push the branch, README at the top, default branch.

## 2. Track B: the model (Hugging Face)

- [ ] B1 Contents: patched GGUF shards (139 GB), MXFP4 expert records (300 GB), manifest, tallies, tokenizer/config.
- [x] B2 Verify the publisher's current Engram file works: loader change (merged layout), boot test, live server on it.
- [ ] B3 `delta/`: dense patch (870 MB), expert-record patch (3.2 GB), tallies.
- [ ] B4 Model card.
- [ ] B5 `SHA256SUMS`, upload, verify by re-download.

## 3. Documentation set

- [ ] `README.md` (first version done), `RUNNING.md`, `docs/measurements.md`, `docs/method.md`, `docs/architecture.md`, `docs/quality.md`, `docs/speed.md`, `docs/history.md`, `CHANGELOG.md`, `CREDITS.md`, `LICENSE`, `LICENSES/`, `NOTICE`, `SECURITY.md`, `CONTRIBUTING.md`, `NOT-YET-PUBLISHED.md`, `LIMITATIONS.md`.

## 4. Verification

- [ ] V1 The reconstruction diff is clean and our delta is fully explained.
- [ ] V2 Applying our delta to the reconstructed upstream gives a tree identical to the live engine.
- [ ] V3 A fresh record build from stock reproduces our records.
- [ ] V4 Uploaded files verify by checksum after re-download.
- [ ] V5 Secrets scan of the whole tree.
