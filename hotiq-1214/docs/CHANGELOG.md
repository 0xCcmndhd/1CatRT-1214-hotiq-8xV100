# Changelog

## 0.1.0 — 2026-12-25

First release.

- **Engine tree:** 1CatRT V1 `899e9ed331` + Volta sPLIt + Volta Max uPLIft + AmPLIfy
  kit `PP3KIT23-over-cut` + the `hotiq-1214` overlay.
- **hotiq-1214 overlay:** 12 files (6 modified, 6 stubs/shims), `MANIFEST`,
  `apply.sh`, `rollback.sh`, `patches/`, `files/`.
- **Kit:** serve configs (S0, S1, S2), build scripts, tally tools, fidelity harness,
  venv pins.
- **Engram:** the loader accepts ISTA-DASLab's current single-tensor sidecar (merged
  layout); the payload is byte-identical to the older two-tensor file.
- **Tests:** `make test`, `make check`; CI workflow `hotiq-1214.yml`.
- **Docs:** README, RUNNING, measurements, method, architecture, quality, speed,
  history.
