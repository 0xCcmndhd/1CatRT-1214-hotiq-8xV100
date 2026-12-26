# Running it

This guide is for the fork branch (`v100-1214-hotiq`), which already carries the full
engine tree with the `hotiq-1214` overlay applied. If you come from 1Cat with your own
engine tree, apply `hotiq-1214/` first (see `hotiq-1214/README.md`), then follow the
same steps from section 3.

The build serves DeepSeek-V4.1-Flash-1214 hot_iq on one 8×V100-32GB host (PP2×TP4).
Three builds are described: **S2** (Unbound, the release build), **S1** (stock, real
tally) and **S0** (stock, placeholder tally).

## 1. Requirements

These are the host and toolchain we ran on, not a tested minimum. The hard
requirements are the eight-card PP2×TP4 layout, the disk for the model inputs, and
the pinned toolchain (the compiled extensions are ABI-tied to the venv's torch).

- Eight Tesla V100-SXM2-32GB, two pipeline stages of four (PP2×TP4). The shared
  Engram reader requires local TP4.
- Linux, Python 3.12, CUDA 12.8, torch 2.10.0+cu128, gcc-14.
- About 560 GB of model inputs (section 2), plus the engine tree and its build.
- 214 GB of host RAM on our host; a lower-RAM host has not been tested. The Engram
  tables are read from the file with `pread`, not loaded into RAM.

## 2. Model inputs

| Input | Size | Where |
|---|---|---|
| GSQ-RCO IQ2_XXS GGUF, 5 shards | 138.81 GB | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (MIT) |
| Engram IQ4_NL sidecar | 110.60 GB | the same repository, `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` (sha256 `ddac0174…`) |
| Config, tokenizer, chat template | small | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT) |
| DSpark drafter, FP8, 3 shards | 7.93 GB | the same repository |
| unsloth importance matrix | 789 MB | `unsloth/…` (used when re-encoding edited tensors) |
| nokeep Unbound overlay | 22.65 MB | `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` (Apache-2.0) |
| MXFP4 expert records | 300 GB | the Hugging Face model repository (S2), or rebuilt (section 4) |
| Tallies | 0.1 MB each | `hotiq-1214/kit/tally/` (S0, S1); S2's in the model repository |

The Engram sidecar: our loader accepts both ISTA-DASLab layouts, the older two-tensor
file and the current single-tensor file (`per_layer_token_embd.weight`). The payloads
are byte-identical; only the header differs. Use the current file.

## 3. Build the engine

The scripts expect this layout under `ENGINE_HOME`:

    $ENGINE_HOME/src-pp2/      this repository (the engine tree)
    $ENGINE_HOME/.venv-pp2/    the venv
    $ENGINE_HOME/run-pp2/      runtime state and caches
    $ENGINE_HOME/amply1214/    PLI's AmPLIfy repository at 91bb283 (tree 7a2a44e8; the kit's lib/ sources)
    $ENGINE_HOME/kitlibs/      the ten kit libraries built from amply1214/kit/PP3KIT23-over-cut/lib

```bash
export ENGINE_HOME=/srv/hotiq-1214
mkdir -p $ENGINE_HOME && cd $ENGINE_HOME
git clone https://github.com/0xCcmndhd/1CatRT-1214-hotiq-8xV100 src-pp2
git clone https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4 amply1214
git -C amply1214 checkout 91bb283
mkdir -p run-pp2
```

Build the venv at `$ENGINE_HOME/.venv-pp2` (Python 3.12), with the build packages the
wheel needs (`patchelf` is not in `requirements-venv.txt`):

```bash
python3.12 -m venv $ENGINE_HOME/.venv-pp2
$ENGINE_HOME/.venv-pp2/bin/pip install -r $ENGINE_HOME/src-pp2/hotiq-1214/kit/requirements-venv.txt
$ENGINE_HOME/.venv-pp2/bin/pip install 'setuptools>=77.0.3,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9' 'patchelf>=0.19.1' 'cmake>=3.26.1' ninja packaging wheel build jinja2 regex
$ENGINE_HOME/.venv-pp2/bin/pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
# build the wheel from the tree (TORCH_CUDA_ARCH_LIST=7.0, CMAKE_CUDA_ARCHITECTURES=70, MAX_JOBS=4).
# setup.py calls patchelf to strip the RPATH, so the venv's bin must be on PATH.
export PATH=$ENGINE_HOME/.venv-pp2/bin:$PATH
cd $ENGINE_HOME/src-pp2 && TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70 MAX_JOBS=4 $ENGINE_HOME/.venv-pp2/bin/pip install .
```

Then the compiled libraries:

```bash
# the engine's own libraries (from the tree)
cd $ENGINE_HOME/src-pp2
(cd benchmarks/deepseek_v41/v41idx  && TORCH_CUDA_ARCH_LIST=7.0 $ENGINE_HOME/.venv-pp2/bin/python build.py)
(cd benchmarks/deepseek_v41/v41pidx && TORCH_CUDA_ARCH_LIST=7.0 $ENGINE_HOME/.venv-pp2/bin/python build.py)
mkdir -p benchmarks/deepseek_v41/v41k/build
(cd benchmarks/deepseek_v41/v41k    && TORCH_CUDA_ARCH_LIST=7.0 $ENGINE_HOME/.venv-pp2/bin/python build.py)
(cd benchmarks/deepseek_v41/v41prefmoe && TORCH_CUDA_ARCH_LIST=7.0 $ENGINE_HOME/.venv-pp2/bin/python build.py)
# the ten kit libraries (from the AmPLIfy kit's lib/)
ENGINE_HOME=$ENGINE_HOME bash hotiq-1214/kit/build/build_kitlibs.sh
```

The kit libraries are built from the AmPLIfy kit's `lib/` sources; the kit's
`MANIFEST` pins their sha256. `build_kitlibs.sh` takes `ENGINE_HOME`, `KIT_LIB` and
`KITLIBS_OUT`. Copy each built library into both trees at the path the code loads it
from (`src-pp2/vllm/…` and `.venv-pp2/…/site-packages/vllm/…`), then write its
sha256 into the `.sha256` file beside it:

| built (in `kitlibs/`) | installed as (under `vllm/`) |
|---|---|
| `v41k23/v41k23_ops.so` | `model_executor/kernels/v41k23_ops.so` |
| `v41decode/v41decode_ops.so` | `model_executor/kernels/v41decode_ops.so` |
| `v41retry/v41retry.so` | `model_executor/kernels/v41retry.so` |
| `v41_push_hc6/v41_push_hc6_sm70.so` | `model_executor/kernels/v41_push_hc6_sm70.so` |
| `v41mhc/v41mhc.so` | `model_executor/kernels/mhc/v41mhc/build/v41mhc.so` |
| `v41pf20/v41pf20.so` | `model_executor/layers/v41pf20.so` |
| `v41pfw2/v41pfw2.so` | `model_executor/layers/fused_moe/experts/v41pfw2.so` |
| `v41qpn576/v41qpn576.so` | `model_executor/layers/fused_moe/experts/v41qpn576.so` |
| `v41tiles/v41tiles.so` | `model_executor/layers/fused_moe/experts/v41tiles.so` |
| `v41idx3/v41idx3.so` | `models/deepseek_v41/v41idx3/build/v41idx3.so` |

The `.sha256` pins are path-dependent: the build embeds the venv's include paths, so
a library built from another `ENGINE_HOME` has a different sha256 and the engine
refuses it at load (`… library digest mismatch`). After copying, write the built
libraries' sha256 into their `.sha256` files in both trees:

```bash
for tree in $ENGINE_HOME/src-pp2 $ENGINE_HOME/.venv-pp2/lib/python3.12/site-packages; do
  for pin in $(find $tree/vllm -name 'v41*.sha256'); do
    sha256sum "${pin%.sha256}.so" | cut -d' ' -f1 > "$pin"
  done
done
```

The upstream commits this tree is built on: 1CatRT V1 `899e9ed331`, Volta sPLIt
`ad365804d68f` (tree `1645235d39e7`), Volta Max uPLIft `be7fcc00f493` (tree
`fd266e671684`), AmPLIfy `91bb283cb018` (tree `7a2a44e8283c`; kit `PP3KIT23-over-cut`,
92 rows). The upstream histories were rewritten on 2026-12-26; the tree hashes are
the stable identifiers. The public AmPLIfy HEAD has since moved to a 176-row kit 23;
check out `91bb283`.

## 4. Pack the records

**S2 (Unbound).** The records are in the Hugging Face model repository. To rebuild
them from the stock records and the edited checkpoint:

```bash
python hotiq-1214/kit/build/rebuild_records_unbound.py check   # encoder proof, writes nothing
python hotiq-1214/kit/build/rebuild_records_unbound.py build   # 116 files, 4 workers
python hotiq-1214/kit/build/patch_unbound_s2.py --dense-only   # 113 tensor groups in the shard copy
python hotiq-1214/kit/build/verify_shard_copy.py               # verify the patched shard copy
```

**S1 / S0 (stock).** The stock records are not in the repository (279 GiB). Two
routes:

1. Rebuild with `hotiq-1214/kit/build/build_records_1214.py` from the public
   `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4` checkpoint (edit its `BASE` path).
2. Derive from the S2 records: the S2 records directory has all 160 files (116
   rebuilt, 44 hard-linked to the stock); the 116 differ only in the `w2` part, so
   reverting them with the stock checkpoint gives the stock records.

## 5. The tally

- **S2:** `tally-real-unbound.npz` (in the model repository).
- **S1:** `hotiq-1214/kit/tally/tally-real-20261225.npz`.
- **S0:** `hotiq-1214/kit/tally/tally-placeholder.npz`.

To collect a fresh tally on a running server: `collect_tally.py`, `tally_campaign.py`,
`tally_build.py` (in `hotiq-1214/kit/tally/`).

## 6. Launch

```bash
cd $ENGINE_HOME/src-pp2/hotiq-1214/kit/serve
PROFILE=serve-1214-hotiq-s2-ista.yaml bash run_1214.sh hotiq-s2-ista
```

The published profile binds `127.0.0.1`; set `host: 0.0.0.0` if the server must be
reachable from other hosts (put an authenticating proxy in front of it).

`run_1214.sh` sources `env.sh` and `rec.env`, sets the switch set, and starts the
server on `:18042`. The profile sets `max-model-len: 524288`, `max-num-seqs: 1`,
`tensor-parallel-size: 4`, `pipeline-parallel-size: 2`, the DSpark-5 drafter, and the
paths to the model, the Engram file, the records and the tally.

Boot takes about 19 minutes (weight load and CUDA graph capture). The first request
after boot is about 3× slower than steady state.

Verify:

```bash
curl http://127.0.0.1:18042/v1/models
curl http://127.0.0.1:18042/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":64,"temperature":0}'
python3 hotiq-1214/kit/harness/fidelity_run.py <tag>          # speed, facts, PPL
python3 hotiq-1214/kit/harness/fidelity_compare.py <A> <B>    # compare two captures
python3 hotiq-1214/kit/harness/paired_probes.py <tag>         # compliance probes
```

## 7. Stop

```bash
kill -TERM -- -$(cat state/<name>.pid)
```

Then confirm no `vllm.entrypoints` processes remain and the GPUs are free.

## 8. CPU checks

```bash
make test    # overlay self-test (reverse-patch, apply, rollback) and config/constants
make check   # secrets scan, no private/backup/binary files tracked, MANIFEST consistency
```

## 9. The three builds

| Build | Profile | Weights | Records | Tally |
|---|---|---|---|---|
| S0 | `serve-1214-hotiq-s0.yaml` | stock GSQ-RCO | stock | placeholder |
| S1 | `serve-1214-hotiq-s1.yaml` | stock GSQ-RCO | stock | real (stock) |
| **S2** | `serve-1214-hotiq-s2-ista.yaml` | Unbound (patched shards) | Unbound | real (Unbound) |
