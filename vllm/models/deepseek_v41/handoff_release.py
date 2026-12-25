"""Stub for the unpublished f20d155 handoff_release module.

The real module returns the caching allocator free segments at long prefill
entry/exit so driver-free VRAM stays >= 1 GB. No-op here.
"""


def release_entry(tokens, sends_hidden):
    return None


def release_exit(tokens, sends_hidden):
    return None
