"""Stub: prompt lookup drafts (VLLM_V41_LOOKUP) are disabled in this build."""


class LookupConfig:
    @classmethod
    def from_env(cls):
        return None


class LookupDrafts:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("VLLM_V41_LOOKUP is disabled in this build")
