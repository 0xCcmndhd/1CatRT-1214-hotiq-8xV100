# History

A short record of how this build came about. The full attempt ledger is not published.

- **2026-12-16 → 12-24:** earlier attempts on the old fork (the 1017 engine, EXL3 and
  other routes) were tried and set aside; they are not part of this release.
- **2026-12-24:** the hot_iq splice was built on the new engine (1CatRT V1 `899e9ed331`
  + Volta sPLIt + Volta Max uPLIft + AmPLIfy kit `PP3KIT23-over-cut`): stock MXFP4
  expert records (160 files, 279 GiB), a placeholder tally, and the first boot (S0).
- **2026-12-25:** the Engram offset fix (`gguf_files.py`, fix 16) and the
  `v41_multi_seq_drafts` field (`v1/outputs.py`, fix 17); the real routing tally and
  S1; the Unbound overlay applied and S2; the Engram loader change for ISTA-DASLab's
  current sidecar and its boot test; the live server moved to the publisher's file.
- **2026-12-25 (late):** the release repository: the `hotiq-1214` overlay, the kit
  directory, the tests and CI, the README and these docs.
- **2026-12-26:** independent audit fixes (delta copy default, history rewrite to drop
  host names, issue and vulnerability reporting, licence split, change notices,
  credits, checksum additions); the clone-and-go build walk (A4) and its findings
  (path-dependent `.sha256` pins, build deps, kit-lib copy); the upstream histories
  were rewritten and the pins updated to the new commits (same trees).
