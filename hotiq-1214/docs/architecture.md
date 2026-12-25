# Architecture

## The engine

The engine is 1CatRT V1 (1Cat-vLLM at `899e9ed331`) with:

- Volta sPLIt: the 49-patch series and production patches 0050–0059;
- Volta Max uPLIft: 5 patches and 9 new files (the native NVFP4-8R expert path);
- AmPLIfy kit `PP3KIT23-over-cut`: 92 files over the base engine `f20d155`;
- our `hotiq-1214` overlay: 12 files.

The base `f20d155` is not public; the fork tree carries the gap-fillers (six stubs and
two small additions) for the modules it lacks.

## Layout

- **PP2×TP4**: two pipeline stages of four cards. Tensor parallelism stays inside a
  stage; the hand-off between stages goes over PCIe.
- **Stages**: stage 0 = layers 0–19, stage 1 = layers 20–39.
- **KV cache**: 2,076,870 tokens; `max-model-len` 524,288; `max-num-seqs` 1.
- **Drafter**: DSpark-5 (5 speculative tokens a round).
- **Engram**: shared reader over TP4 (`SharedEngramIO`), rows read with `pread` from
  the sidecar into a small shared host arena; the tables are not loaded into RAM.
- **Expert cache**: the hot experts are MXFP4 records in HBM; the warm experts are
  IQ2_XXS in the GGUF shards.
- **Kernels**: the engine's own libraries (`v41k`, `v41idx`, `v41pidx`, `v41prefmoe`)
  and the ten kit libraries (`v41k23`, `v41mhc`, `v41pf20`, `v41pfw2`, `v41qpn576`,
  `v41tiles`, `v41decode`, `v41idx3`, `v41retry`, `v41_push_hc6_sm70`).
- **Store modules**: withheld upstream; `VLLM_V41_STORE=1` does not boot from the
  published files.
