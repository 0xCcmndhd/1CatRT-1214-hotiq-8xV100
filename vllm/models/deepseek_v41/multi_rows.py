"""Stub: multi-request decode steps (VLLM_V41_MULTI_ROWS) are disabled in this build."""

ENABLED = False
MAX_ROWS = 24
REQUEST_ROWS = 6
MAX_REQUESTS = 4


class Segments(tuple):
    """Row counts of the requests in one multi-request step."""


def current():
    return None


def step(segments):
    return None


def segments_of(rows):
    return (int(rows),)


def row_cap(max_m):
    return max_m
