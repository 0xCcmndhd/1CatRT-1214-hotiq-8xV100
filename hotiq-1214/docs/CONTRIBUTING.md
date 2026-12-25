# Contributing

Issues and pull requests are welcome.

- Run `make check` and `make test` before opening a PR; CI runs both.
- The `hotiq-1214/` overlay follows the kit pattern: `MANIFEST` with baseline and new
  SHA-256 per file, `apply.sh` / `rollback.sh`, `patches/` as unified diffs. If you
  change a file in the overlay, update `files/`, `patches/` and `MANIFEST` together.
- Files under `hotiq-1214/` are ours and are offered under MIT + NO CLAUDE
  (MITNC-1.0). Upstream engine files keep their Apache-2.0 licence; mark any upstream
  file you change.
- Do not commit secrets, private paths, host names or model weights.
