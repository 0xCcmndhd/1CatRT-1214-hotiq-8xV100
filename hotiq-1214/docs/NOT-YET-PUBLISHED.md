# Not yet published

What is withheld from this repository, and why:

- **Credentials and environment files** — API keys, tokens, passwords. Never
  committed; `make check` scans for them.
- **Raw logs and captures** — server logs, the fidelity captures, the attempt ledger
  and the private notes. They contain host paths, host names and LAN addresses.
- **Host layout** — the exact host paths and the machine names. The scripts default
  to the layout we used (`/opt/1cat/...`); override `ENGINE_HOME` for yours.
- **The store modules** — withheld upstream (the AmPLIfy kit's `v41_store` files);
  `VLLM_V41_STORE=1` does not boot from the published files.
- **The `f20d155` base** — not public; the fork tree carries the gap-fillers for the
  modules it lacks.
- **Model weights** — not in this repository; they are on Hugging Face (see
  `RUNNING.md`).
