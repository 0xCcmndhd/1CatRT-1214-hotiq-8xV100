#!/usr/bin/env python3
"""CPU test of the S2 profile and the record/Engram constants."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OVERLAY = os.path.dirname(HERE)
REPO = os.path.dirname(OVERLAY)

y = open(os.path.join(OVERLAY, "kit/serve/serve-1214-hotiq-s2-ista.yaml")).read()
for key in ("model:", "hf-config-path:", "tokenizer:", "tokenizer-mode: deepseek_v41",
            "served-model-name: deepseek-v4.1-flash", "port: 18042",
            "tensor-parallel-size: 4", "pipeline-parallel-size: 2",
            "max-model-len: 524288", "max-num-seqs: 1",
            "engram_path:", "nvfp4_8r_packs:", "nvfp4_8r_tally:",
            "nvfp4_8r_residency: hot_iq", "num_speculative_tokens: 5"):
    assert key in y, f"profile missing {key!r}"
assert "engram-ista-current" in y and "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" in y
assert "gsq-rco-1214-unbound" in y and "experts-mxfp4-1214-unbound" in y
assert "tally-real-unbound.npz" in y

b = open(os.path.join(OVERLAY, "kit/build/rebuild_records_unbound.py")).read()
assert "EXPERT_BYTES, TP, EXPERTS = 4_874_240, 4, 384" in b
assert "W2_BYTES = ROWS * 320 + ROWS * 20" in b
assert 5120 * 320 + 5120 * 20 == 1_740_800
assert 4_874_240 - 1_740_800 == 3_133_440

e = open(os.path.join(REPO, "vllm/model_executor/layers/deepseek_v41_engram_io.py")).read()
assert "_MERGED_ENGRAM_ROWS = (384_006_168, 384_016_682)" in e
assert 384_006_168 + 384_016_682 == 768_022_850
assert 384_006_168 * 144 == 55_296_888_192
print("config + constants test OK")
