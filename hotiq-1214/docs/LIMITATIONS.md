# Limitations

- **One host, one request at a time.** `max_num_seqs=1`; concurrency is not supported
  in this build.
- **First request after boot is slow** (about 3× slower than steady state).
- **Boot takes about 19 minutes** (weight load and CUDA graph capture).
- **Stage-1 2-bit routes at 36.8%.** The Unbound router-bias shift misaligned the S1
  tally; a fresh tally on S2 would recover some 4-bit coverage.
- **The `f20d155` base is not public.** The upstream kits do not compose to the live
  engine on their own; our tree carries six stubs/shims and two small additions for
  the missing modules.
- **The store modules are withheld upstream.** `VLLM_V41_STORE=1` does not boot from
  the published files.
- **The old Engram file is gone.** ISTA-DASLab's earlier revision (`ad1e8991`) is no
  longer downloadable; the current file has the same payload in a new layout, which
  our loader accepts.
- **Boot-to-boot nondeterminism.** Same-process captures are bit-identical; fresh
  boots differ slightly (PPL within 0.2%, top-1 agreement 94.1–99.6%).
- **Requirements are what we ran on**, not a tested minimum: 8× V100-32GB PP2×TP4,
  214 GB host RAM, the pinned toolchain. A lower-RAM host or other toolchain versions
  have not been tested.
- **The stock records (279 GiB) are not in the repository**; rebuild them from the
  public LibertAIDAI checkpoint or derive them from the S2 records.
- **KV differs between S1 and S2.** The compressed KV rows diverge at every source
  layer (cos 0.98-0.9999; see `measurements.md`): the tier plan changes the
  hot/warm expert split across the whole stage and the overlay edits layers 7-38.
  The two builds' KV caches are not interchangeable.
