#!/usr/bin/env python3
"""Build nvfp4-8r-mxfp4-v2-id-order expert records from the 1214 base MXFP4 experts."""
import json, struct, sys, time
from pathlib import Path
import numpy as np

BASE = Path("/opt/model-tank/dsv41-1214-base")
OUT = Path("/opt/1cat/unbound-build/experts-mxfp4-1214")
EXPERT_BYTES = 4_874_240
LAYERS = 40
EXPERTS = 384
TP = 4
ROWS = 576  # 2304 / 4

def main():
    idx = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    OUT.mkdir(parents=True, exist_ok=True)
    headers = {}
    def tensor(name):
        shard = idx[name]
        path = BASE / shard
        if shard not in headers:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            headers[shard] = (path, 8 + n, hdr)
        path, base, hdr = headers[shard]
        info = hdr[name]
        begin, end = info["data_offsets"]
        arr = np.memmap(path, dtype=np.uint8, mode="r", offset=base + begin, shape=(end - begin,))
        return arr, info["shape"], info["dtype"]

    t0 = time.time()
    for layer in range(LAYERS):
        files = [open(OUT / f"L{layer:02d}-r{r}.bin", "wb") for r in range(TP)]
        try:
            for e in range(EXPERTS):
                p = f"layers.{layer}.ffn.experts.{e}."
                w1, s1, _ = tensor(p + "w1.weight")
                w1s, _, _ = tensor(p + "w1.scale")
                w3, s3, _ = tensor(p + "w3.weight")
                w3s, _, _ = tensor(p + "w3.scale")
                w2, s2, _ = tensor(p + "w2.weight")
                w2s, _, _ = tensor(p + "w2.scale")
                w1 = w1.reshape(s1); w1s = w1s.reshape(2304, 160)
                w3 = w3.reshape(s3); w3s = w3s.reshape(2304, 160)
                w2 = w2.reshape(s2); w2s = w2s.reshape(5120, 72)
                for r in range(TP):
                    a, b = r * ROWS, (r + 1) * ROWS
                    files[r].write(w1[a:b].tobytes())
                    files[r].write(w1s[a:b].tobytes())
                    files[r].write(w3[a:b].tobytes())
                    files[r].write(w3s[a:b].tobytes())
                    codes = np.zeros((5120, 320), np.uint8)
                    scales = np.full((5120, 20), 127, np.uint8)
                    codes[:, :288] = w2[:, r * 288:(r + 1) * 288]
                    scales[:, :18] = w2s[:, r * 18:(r + 1) * 18]
                    files[r].write(codes.tobytes())
                    files[r].write(scales.tobytes())
        finally:
            for f in files:
                f.close()
        print(f"layer {layer} done {time.time()-t0:.0f}s", flush=True)
    manifest = {
        "format": "nvfp4-8r-mxfp4-v2-id-order",
        "num_layers": LAYERS, "tp_ranks": TP, "num_experts": EXPERTS,
        "expert_bytes": EXPERT_BYTES,
        "file": "L{layer:02d}-r{rank}.bin",
        "comment": "1214 base MXFP4 experts (deepseek-ai/DeepSeek-V4.1-Flash-1214) in expert-id order",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("ALLDONE", flush=True)

if __name__ == "__main__":
    main()
