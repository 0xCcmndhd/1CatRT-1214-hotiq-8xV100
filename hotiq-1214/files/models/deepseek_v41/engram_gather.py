"""Compatibility shim: gather_and_gate over the sPLIt engine apply_engram_gate."""
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.deepseek_v41_engram import apply_engram_gate


def gather_and_gate(projected_local, residual, q_weight, k_weight, valid_tokens, rows=0):
    projected = tensor_model_parallel_all_gather(projected_local, dim=-1)
    return apply_engram_gate(residual, projected, q_weight, k_weight, valid_tokens, inplace=True)
