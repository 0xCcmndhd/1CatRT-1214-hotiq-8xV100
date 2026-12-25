# SPDX-License-Identifier: Apache-2.0
"""Stub for the unpublished f20d155 v41_group_graphs module.

VLLM_V41_GROUP_GRAPHS is off by default; enabled() returns False so group
steps run eager (the sPLIt path). The symbols exist only to satisfy imports
and type annotations in v41_multi_seq.py.
"""
from __future__ import annotations

import os
from typing import Any

GROUP_ROWS = (1, 2, 3, 4, 5, 6)


def enabled() -> bool:
    return os.environ.get("VLLM_V41_GROUP_GRAPHS", "0") == "1"


def slot_tuples(capacity: int, group_size: int):
    return ()


class GroupGraphManager:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("VLLM_V41_GROUP_GRAPHS is not available in this build")


def select(plan: Any, group_managers: dict) -> Any:
    return None
