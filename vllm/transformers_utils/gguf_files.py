# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by 0xCcmndhd (2026-12-25): Engram shim for the llama.cpp-layout GGUF (fix 16) — see hotiq-1214/patches/
"""Resolve and validate GGUF checkpoint files before model allocation."""

from pathlib import Path

import gguf
import regex as re
from huggingface_hub import hf_hub_download

from vllm.transformers_utils.gguf_tensor_reader import GGUFReader


def gguf_shard_paths(path: str | Path) -> list[Path]:
    path = Path(path)
    match = re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.gguf", path.name)
    if match is None:
        if not path.is_file():
            raise FileNotFoundError(path)
        return [path]
    prefix, index, total = match.groups()
    if not 1 <= int(index) <= int(total):
        raise ValueError(f"Invalid GGUF shard index: {path.name}")
    paths = [
        path.with_name(f"{prefix}-{i:0{len(index)}d}-of-{total}.gguf")
        for i in range(1, int(total) + 1)
    ]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing GGUF shards: {', '.join(missing)}")
    return paths


def resolve_gguf_file(
    model: str | Path,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
) -> Path:
    """Resolve a local file, Hub filename, or Hub quantization selector."""
    path = Path(model)
    if path.is_file():
        return path
    model = str(model)
    if model.endswith(".gguf") and not path.is_absolute():
        parts = model.split("/")
        if len(parts) < 3:
            raise FileNotFoundError(f"Not a Hub GGUF filename reference: {model}")
        repo_id, filename = "/".join(parts[:2]), "/".join(parts[2:])
    elif ":" in model:
        from .gguf_utils import get_gguf_file_path_from_hf

        repo_id, quant = model.rsplit(":", 1)
        filename = get_gguf_file_path_from_hf(repo_id, quant, revision=revision)
    else:
        raise FileNotFoundError(f"Not a GGUF checkpoint reference: {model}")
    match = re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.gguf", filename)
    filenames = [filename]
    if match is not None:
        prefix, index, total = match.groups()
        if not 1 <= int(index) <= int(total):
            raise ValueError(f"Invalid GGUF shard index: {filename}")
        filenames = [
            f"{prefix}-{i:0{len(index)}d}-of-{total}.gguf"
            for i in range(1, int(total) + 1)
        ]
    downloaded = {
        name: Path(
            hf_hub_download(
                repo_id, name, revision=revision, cache_dir=cache_dir, token=token
            )
        )
        for name in filenames
    }
    return downloaded[filename]


def gguf_tensor_index(paths: list[Path]) -> dict[str, gguf.ReaderTensor]:
    """Reject duplicate tensors and inconsistent split metadata.

    Reader tensors keep the mmap-backed data alive; their payload is not copied.
    """
    tensors = {}
    architecture = None
    declared_total = None
    first_reader = None
    for index, path in enumerate(paths):
        reader = GGUFReader(path)
        if index == 0:
            first_reader = reader
        field = reader.get_field("general.architecture")
        arch = field.contents() if field is not None else None
        if index == 0:
            architecture = arch
        elif arch is not None and arch != architecture:
            raise ValueError(f"Conflicting GGUF architecture in shard {path.name}")
        for key, expected in (("split.count", len(paths)), ("split.no", index)):
            if (
                field := reader.get_field(key)
            ) is not None and field.contents() != expected:
                raise ValueError(f"Invalid GGUF {key} in {path.name}")
        if (field := reader.get_field("split.tensors.count")) is not None:
            count = field.contents()
            if declared_total is not None and declared_total != count:
                raise ValueError("Conflicting GGUF split.tensors.count")
            declared_total = count
        for tensor in reader.tensors:
            if tensor.name in tensors:
                raise ValueError(f"Duplicate GGUF tensor {tensor.name!r}")
            tensors[tensor.name] = tensor
    if declared_total is not None and declared_total != len(tensors):
        raise ValueError(
            f"GGUF declares {declared_total} tensors, found {len(tensors)}"
        )
    return _v41_llamacpp_engram_shim(tensors, first_reader)


def _v41_llamacpp_engram_shim(tensors, reader):
    """Convert the ISTA-DASLab 1214 llama.cpp-layout GGUF to the 1Cat layout.

    The 1214 GSQ-RCO GGUF folds q_weight*k_weight into blk.L.engram_gate.weight
    (exact: the reference only ever uses the product), names wkv
    blk.L.engram_kv.weight, carries a VL router bias blk.L.exp_probs_b_vl.bias,
    and keeps the Engram hash constants in metadata instead of tensors.
    """
    if "blk.1.engram_gate.weight" not in tensors:
        return tensors
    import numpy as np
    import gguf

    def field(name):
        f = reader.get_field(name)
        if f is None:
            raise ValueError(f"V4.1 llama.cpp GGUF is missing metadata {name}")
        return f.contents()

    token_map = np.asarray(field("deepseek41.engram.token_map"), dtype=np.int32)
    primes = np.asarray(field("deepseek41.ple.head_vocab_sizes"), dtype=np.int64).reshape(2, 24)
    offsets = np.asarray(field("deepseek41.ple.head_offsets"), dtype=np.int64).reshape(2, 24)
    # llama.cpp numbers the heads of both layers in one running table (layer
    # 14 starts at layer 1's row count). The 1Cat reader indexes each layer's
    # own table, and engram_offsets.weight in 1Cat-layout files starts at 0
    # for every layer, so make each layer's offsets relative to its own table.
    for channel in range(2):
        span = offsets[channel] - offsets[channel, 0]
        if not np.array_equal(
            span, np.concatenate(([0], np.cumsum(primes[channel])[:-1]))
        ):
            raise ValueError(
                "V4.1 llama.cpp GGUF head offsets do not follow the head sizes"
            )
    offsets = offsets - offsets[:, :1]
    multipliers = np.asarray(field("deepseek41.ple.layer_multipliers"), dtype=np.int64).reshape(2, 4)

    def synth(name, tensor_type, shape, data):
        return gguf.ReaderTensor(
            name=name,
            tensor_type=tensor_type,
            shape=np.asarray(shape, dtype=np.uint32),
            n_elements=int(data.size),
            n_bytes=int(data.nbytes),
            data_offset=0,
            data=data,
            field=None,
        )

    out = {}
    for name, tensor in tensors.items():
        if name.endswith(".exp_probs_b_vl.bias"):
            continue
        if name.endswith(".engram_gate.weight"):
            name = name[: -len("engram_gate.weight")] + "engram_q.weight"
        elif name.endswith(".engram_kv.weight"):
            name = name[: -len("engram_kv.weight")] + "engram_wkv.weight"
        out[name] = tensor
    for layer in (1, 14):
        out[f"blk.{layer}.engram_k.weight"] = synth(
            f"blk.{layer}.engram_k.weight",
            gguf.GGMLQuantizationType.F32,
            (5120, 4),
            np.ones((4, 5120), dtype=np.float32),
        )
    out["engram_token_map.weight"] = synth(
        "engram_token_map.weight", gguf.GGMLQuantizationType.I32, (token_map.size,), token_map
    )
    out["engram_primes.weight"] = synth(
        "engram_primes.weight", gguf.GGMLQuantizationType.I64, (24, 2), primes
    )
    out["engram_offsets.weight"] = synth(
        "engram_offsets.weight", gguf.GGMLQuantizationType.I64, (24, 2), offsets
    )
    out["engram_multipliers.weight"] = synth(
        "engram_multipliers.weight", gguf.GGMLQuantizationType.I64, (4, 2), multipliers
    )
    return out
