from .uniform import Policy, UniformPolicy
from .llm import LLMPolicy, LLMPolicyStats, parse_response, render_state, state_cache_key

__all__ = [
    "Policy",
    "UniformPolicy",
    "LLMPolicy",
    "LLMPolicyStats",
    "parse_response",
    "render_state",
    "state_cache_key",
    "TransformerPolicy",  # imported lazily to avoid forcing torch as a hard dep
]


def __getattr__(name):
    if name == "TransformerPolicy":
        from .transformer import TransformerPolicy as _T
        return _T
    raise AttributeError(name)
