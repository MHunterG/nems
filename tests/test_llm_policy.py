"""Tests for LLMPolicy using a mock client (no real API calls).

The tests verify:
- prompt structure includes vocab + state rendering
- response parsing handles strict / messy / malformed inputs
- caching prevents duplicate API calls
- batch interface routes through cache + sub-batches correctly
- search engine drives the LLMPolicy without crashing on a simple target
"""
from __future__ import annotations

import json

import pytest

from eml.compiler import compile_formula
from eml.rpn import EML_TOKEN
from eml.tree import Const, Eml, Var
from policy.llm import (
    LLMPolicy,
    _MockLLMClient,
    parse_response,
    render_state,
    state_cache_key,
)
from search import SearchConfig, search_symbolic


VOCAB = ["1", "x", "y", EML_TOKEN]


# ----- Pure parsing tests ------------------------------------------------

def test_parse_response_strict_json():
    out = parse_response('{"1": 1, "x": 3, "y": 0, "E": 0}', VOCAB)
    assert pytest.approx(out["1"], rel=1e-9) == 0.25
    assert pytest.approx(out["x"], rel=1e-9) == 0.75
    assert out["y"] == 0
    assert out["E"] == 0


def test_parse_response_with_prose():
    text = 'Sure, here you go: {"1": 1, "x": 1, "y": 1, "E": 1}\nLet me know if you need more.'
    out = parse_response(text, VOCAB)
    for tok in VOCAB:
        assert pytest.approx(out[tok], rel=1e-9) == 0.25


def test_parse_response_clamps_negatives_and_renormalizes():
    out = parse_response('{"1": -5, "x": 2, "y": 0, "E": 8}', VOCAB)
    assert out["1"] == 0
    assert pytest.approx(out["x"], rel=1e-9) == 0.2
    assert pytest.approx(out["E"], rel=1e-9) == 0.8


def test_parse_response_missing_token_gets_zero():
    out = parse_response('{"x": 1}', VOCAB)
    assert out["x"] == 1.0
    assert out["1"] == 0
    assert out["y"] == 0
    assert out["E"] == 0


def test_parse_response_empty_falls_back_to_uniform():
    out = parse_response("", VOCAB)
    for v in out.values():
        assert pytest.approx(v, rel=1e-9) == 0.25


def test_parse_response_garbage_falls_back_to_uniform():
    out = parse_response("totally not json {{{{{{}", VOCAB)
    for v in out.values():
        assert pytest.approx(v, rel=1e-9) == 0.25


def test_parse_response_zero_total_falls_back_to_uniform():
    out = parse_response('{"1": 0, "x": 0, "y": 0, "E": 0}', VOCAB)
    for v in out.values():
        assert pytest.approx(v, rel=1e-9) == 0.25


# ----- State rendering ---------------------------------------------------

def test_render_empty_state():
    class S:
        stack = ()
    txt = render_state(S())
    assert "empty stack" in txt
    assert "Stack height: 0" in txt


def test_render_simple_state():
    class S:
        stack = (Const("1"), Var("x"), Eml(Const("1"), Var("x")))
    txt = render_state(S(), hint="exp(x)")
    assert "Stack height: 3" in txt
    assert "EML[1,x]" in txt
    assert "Target hint: exp(x)" in txt


# ----- State hashing -----------------------------------------------------

def test_state_cache_key_distinguishes_stacks():
    class S:
        def __init__(self, stack): self.stack = stack
    k1 = state_cache_key(S((Const("1"),)))
    k2 = state_cache_key(S((Var("x"),)))
    assert k1 != k2
    # same stack ⇒ same key
    k3 = state_cache_key(S((Const("1"),)))
    assert k1 == k3


def test_state_cache_key_includes_hint():
    class S:
        stack = (Const("1"),)
    assert state_cache_key(S(), "a") != state_cache_key(S(), "b")


# ----- Mock-driven policy behavior --------------------------------------

def _canned_responder(payload: dict) -> callable:
    """Return a responder that always emits the same JSON dict."""
    s = json.dumps(payload)
    def responder(_: str) -> str:
        return s
    return responder


def test_llm_policy_uses_client_response():
    client = _MockLLMClient(_canned_responder({"1": 0, "x": 10, "y": 0, "E": 0}))
    policy = LLMPolicy(VOCAB, client=client, batch_size=4)

    class S: stack = ()
    out = policy.next_token_probs(S())
    assert pytest.approx(out["x"], rel=1e-9) == 1.0
    assert policy.stats.api_calls == 1
    assert policy.stats.cache_hits == 0


def test_llm_policy_caches_repeat_states():
    calls = [0]
    def responder(_):
        calls[0] += 1
        return '{"1": 1, "x": 1, "y": 1, "E": 1}'
    client = _MockLLMClient(responder)
    policy = LLMPolicy(VOCAB, client=client)

    class S: stack = (Const("1"),)
    policy.next_token_probs(S())
    policy.next_token_probs(S())  # same state — should hit cache
    assert calls[0] == 1
    assert policy.stats.api_calls == 1
    assert policy.stats.cache_hits == 1


def test_llm_policy_falls_back_to_uniform_on_client_error():
    def responder(_): raise RuntimeError("network down")
    client = _MockLLMClient(responder)
    policy = LLMPolicy(VOCAB, client=client)
    class S: stack = ()
    out = policy.next_token_probs(S())
    for v in out.values():
        assert pytest.approx(v, rel=1e-9) == 0.25


def test_llm_policy_no_client_returns_uniform():
    policy = LLMPolicy(VOCAB, client=None)
    class S: stack = ()
    out = policy.next_token_probs(S())
    for v in out.values():
        assert pytest.approx(v, rel=1e-9) == 0.25
    assert policy.stats.api_calls == 0


def test_llm_policy_batch_dedups_within_call():
    n_calls = [0]
    def responder(_):
        n_calls[0] += 1
        return '{"1": 1, "x": 1, "y": 1, "E": 1}'
    client = _MockLLMClient(responder)
    policy = LLMPolicy(VOCAB, client=client, batch_size=1)

    class S:
        def __init__(self, n): self.stack = (Const(str(n)),)
    states = [S(0), S(1), S(0), S(2)]   # 3 unique states, 1 within-batch repeat
    out = policy.next_token_probs_batch(states)
    assert len(out) == 4
    # 3 unique states with batch_size=1 → 3 API calls
    # The duplicate S(0) at index 2 is satisfied via within-batch dedup
    assert n_calls[0] == 3
    assert policy.stats.cache_hits == 1
    assert policy.stats.api_calls == 3


def test_llm_policy_batch_groups_misses():
    """With batch_size > 1 and a responder that emits a JSON array, we should
    see fewer API calls than unique states."""
    n_calls = [0]
    def responder(_):
        n_calls[0] += 1
        return '[{"1": 1, "x": 1, "y": 1, "E": 1}, {"1": 1, "x": 1, "y": 1, "E": 1}]'
    client = _MockLLMClient(responder)
    policy = LLMPolicy(VOCAB, client=client, batch_size=2)

    class S:
        def __init__(self, n): self.stack = (Const(str(n)),)
    states = [S(0), S(1)]
    out = policy.next_token_probs_batch(states)
    assert len(out) == 2
    assert n_calls[0] == 1
    assert policy.stats.api_calls == 1
    assert policy.stats.parse_failures == 0


def test_llm_policy_in_search_loop_finds_exp_x():
    """End-to-end: LLM policy with a strong hint drives search toward exp(x)."""
    # Mock that biases toward x then 1 then E (the RPN of exp(x))
    def responder(prompt: str) -> str:
        if "stack=[(empty stack)]" in prompt or "stack=[]" in prompt:
            return '{"1": 0, "x": 10, "y": 0, "E": 0}'
        if "stack=[x]" in prompt:
            return '{"1": 10, "x": 0, "y": 0, "E": 0}'
        if "stack=[x, 1]" in prompt:
            return '{"1": 0, "x": 0, "y": 0, "E": 10}'
        return '{"1": 1, "x": 1, "y": 1, "E": 1}'

    client = _MockLLMClient(responder)
    policy = LLMPolicy(VOCAB, client=client, batch_size=1, target_hint="exp(x)")
    cfg = SearchConfig(max_depth=2, max_size=5, timeout_sec=5.0)
    target = compile_formula("Exp[x]")
    result = search_symbolic(target, policy, arity=1, config=cfg)
    assert result.found
    # we biased correctly — should be very few API calls
    assert policy.stats.api_calls <= 8
