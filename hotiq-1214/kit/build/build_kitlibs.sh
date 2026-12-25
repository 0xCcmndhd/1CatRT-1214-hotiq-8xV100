#!/usr/bin/env bash
# Build the ten kit libraries of AmPLIfy kit PP3KIT23-over-cut from its lib/ sources.
# Run with the serving venv's Python and CUDA 12.8; no card is touched (CUDA_VISIBLE_DEVICES=).
# Override ENGINE_HOME / KIT_LIB / KITLIBS_OUT for your layout.
set -uo pipefail
ENGINE_HOME=${ENGINE_HOME:-/opt/1cat/pli-engine}
KIT_LIB=${KIT_LIB:-$ENGINE_HOME/amply1214/kit/PP3KIT23-over-cut/lib}
KITLIBS_OUT=${KITLIBS_OUT:-$ENGINE_HOME/kitlibs}
SRC=${SRC:-$ENGINE_HOME/src-pp2}
export PATH="$ENGINE_HOME/.venv-pp2/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} CUDA_VISIBLE_DEVICES= TORCH_CUDA_ARCH_LIST=7.0
PY=$ENGINE_HOME/.venv-pp2/bin/python
OUT=$KITLIBS_OUT
mkdir -p "$OUT"
cd "$KIT_LIB" || exit 1
$PY v41k23/build.py "$OUT/v41k23" && echo DONE_v41k23
$PY v41mhc/build.py "$OUT/v41mhc" && echo DONE_v41mhc
$PY v41pf20/build.py "$OUT/v41pf20" && echo DONE_v41pf20
$PY v41pfw2/build.py "$OUT/v41pfw2" && echo DONE_v41pfw2
$PY v41qpn576/build.py "$SRC" "$OUT/v41qpn576" && echo DONE_v41qpn576
$PY v41tiles/build.py "$SRC" "$OUT/v41tiles" && echo DONE_v41tiles
$PY v41decode/build.py "$OUT/v41decode" && echo DONE_v41decode
$PY v41idx3/build.py "$OUT/v41idx3" && echo DONE_v41idx3
$PY v41retry/prepare.py "$SRC" "$OUT/v41retry" && echo PREP_v41retry
nvcc -std=c++17 --diag-error=940 -Xcompiler=-Werror=return-type -O3 -arch=sm_70 --shared -Xcompiler=-fPIC --ptxas-options=-v -lineinfo -I "$OUT/v41retry" -o "$OUT/v41retry/v41retry.so" "$OUT/v41retry/v41retry.cu"
mkdir -p "$OUT/v41_push_hc6"
nvcc -std=c++17 --diag-error=940 -Xcompiler=-Werror=return-type -O3 -arch=sm_70 --shared -Xcompiler=-fPIC --ptxas-options=-v -lineinfo -o "$OUT/v41_push_hc6/v41_push_hc6_sm70.so" v41_push_hc6/v41_push_hc6.cu
echo ALLDONE
