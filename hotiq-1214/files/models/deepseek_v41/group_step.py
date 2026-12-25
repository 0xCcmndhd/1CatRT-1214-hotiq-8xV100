"""Stub: multi-request decode step plan (VLLM_V41_MULTI_ROWS) is disabled in this build."""


class StepPlan:
    def __init__(self, segments, slots):
        self.segments = segments
        self.slots = slots


def requests(plan, batch):
    raise RuntimeError("VLLM_V41_MULTI_ROWS is disabled in this build")
