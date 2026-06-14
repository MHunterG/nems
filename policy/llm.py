"""LLM-backed policy for neural-guided EML search.

Per the project plan revision (Phase 6 → Phase 4): use a frontier LLM as the
policy network. The expected use:

    >>> from anthropic import Anthropic
    >>> policy = LLMPolicy(vocab=["1", "x", "y", "E"], client=Anthropic())
    >>> probs = policy.next_token_probs(search_state)
    {"1": 0.12, "x": 0.41, "y": 0.05, "E": 0.42}

Cost discipline (per user guidance):
    * Batch up to ~50 partial states per API call (`batch_size`).
    * Cache predictions by canonical state-hash so repeated subtree contexts
      pay once.
    * Use Anthropic prompt caching: the long system prompt (definitions,
      identities, few-shot examples) becomes a cached prefix.

For tests and offline development the policy accepts an injected `client` that
satisfies `LLMClientProtocol` — the real Anthropic SDK satisfies it, and
tests/examples can use `_MockLLMClient` to exercise the policy without any
network dependency or API key.
"""
from __future__ import annotations
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence

from eml.rpn import EML_TOKEN, to_rpn
from eml.tree import Const, Eml, Node, Var


# ----- Protocol mirroring the slim subset of anthropic.Anthropic we use -----

class LLMClientProtocol(Protocol):
    """Minimal surface used by LLMPolicy. anthropic.Anthropic satisfies it."""

    def messages_create(
        self,
        *,
        model: str,
        max_tokens: int,
        system: str,
        messages: list[dict[str, Any]],
    ) -> Any:
        ...


# ----- Prompt construction ------------------------------------------------

DEFAULT_SYSTEM = """\
You score the next RPN token for a bottom-up EML symbolic-regression search.

Operator: EML(x, y) = exp(x) - ln(y) over complex numbers (principal branch of
ln). The pair {{1, EML}} with input variables (x, y) is functionally complete
on the real axis. Token "E" applies EML; it requires stack height >= 2.

Useful identities:
  e^z       = EML(z, 1)            RPN: z 1 E
  ln z      = EML(1, EML(EML(1,z),1))   RPN: 1 1 z E 1 E E
  e         = EML(1, 1)            RPN: 1 1 E
  z^2       requires depth ~5+
  z + w     requires depth ~5+

Vocabulary for this call: {vocab}.

OUTPUT CONTRACT (strict): respond with ONE JSON object and nothing else — no
prose, no preamble, no chain-of-thought, no markdown fences. The object maps
each vocab token to a non-negative weight (the caller renormalizes). Higher
weight = more promising as the next RPN token. Use small integers (0..10).

Example output (for vocab ["1","x","E"], partial=[x], target exp(x)):
  {{"1": 9, "x": 1, "E": 0}}
"""

_RENDER_LIMIT = 32  # max stack subtrees to render in prompt


def render_state(state: Any, hint: Optional[str] = None) -> str:
    """Format a SearchState (or anything with a `.stack` attribute) for the prompt."""
    stack = getattr(state, "stack", ())
    rendered = [_render_subtree(n) for n in stack[:_RENDER_LIMIT]]
    if len(stack) > _RENDER_LIMIT:
        rendered.append(f"…({len(stack) - _RENDER_LIMIT} more)")
    body = ", ".join(rendered) if rendered else "(empty stack)"
    parts = [f"Partial state: stack=[{body}]", f"Stack height: {len(stack)}"]
    if hint:
        parts.append(f"Target hint: {hint}")
    return "\n".join(parts)


def _render_subtree(n: Node, depth_budget: int = 6) -> str:
    if isinstance(n, Const):
        return n.value
    if isinstance(n, Var):
        return n.name
    if isinstance(n, Eml):
        if depth_budget <= 0:
            return "EML[…]"
        return f"EML[{_render_subtree(n.left, depth_budget - 1)},{_render_subtree(n.right, depth_budget - 1)}]"
    return str(n)


# ----- Response parsing ---------------------------------------------------

_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_response(text: str, vocab: Sequence[str]) -> dict[str, float]:
    """Extract a probability distribution from the LLM response.

    Robust to leading/trailing prose: scans for the first JSON object.
    Missing tokens get weight 0; negatives are clamped; weights renormalize.
    Returns a uniform distribution as a fallback if parsing fails entirely.
    """
    obj = _extract_json(text)
    if obj is None:
        return _uniform(vocab)
    weights: dict[str, float] = {}
    for tok in vocab:
        v = obj.get(tok, 0)
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = 0.0
        weights[tok] = max(f, 0.0)
    total = sum(weights.values())
    if total <= 0:
        return _uniform(vocab)
    return {k: v / total for k, v in weights.items()}


def _extract_json(text: str) -> Optional[dict[str, Any]]:
    text = text.strip()
    if not text:
        return None
    try:
        v = json.loads(text)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    for match in _JSON_OBJECT_RE.finditer(text):
        try:
            v = json.loads(match.group(0))
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            continue
    return None


def _uniform(vocab: Sequence[str]) -> dict[str, float]:
    p = 1.0 / len(vocab)
    return {t: p for t in vocab}


# ----- State hashing for cache --------------------------------------------

def state_cache_key(state: Any, hint: str = "") -> tuple:
    """Hashable identity for caching a state's predicted distribution."""
    stack = getattr(state, "stack", ())
    return (hint, tuple(_node_hash(n) for n in stack))


def _node_hash(n: Node) -> tuple:
    if isinstance(n, Const):
        return ("c", n.value)
    if isinstance(n, Var):
        return ("v", n.name)
    if isinstance(n, Eml):
        return ("E", _node_hash(n.left), _node_hash(n.right))
    raise TypeError(type(n))


# ----- Policy implementation ----------------------------------------------

@dataclass
class LLMPolicyStats:
    api_calls: int = 0           # successful round-trips
    api_errors: int = 0          # exceptions raised by the client
    cache_hits: int = 0
    parse_failures: int = 0
    total_states_queried: int = 0
    input_tokens: int = 0        # cumulative across all successful calls
    output_tokens: int = 0
    cache_read_tokens: int = 0   # Anthropic prompt-caching read hits
    cache_creation_tokens: int = 0
    last_error: Optional[str] = None

    def estimated_cost_usd(
        self,
        *,
        input_per_mtok: float = 3.0,        # claude-sonnet-4-6 input
        output_per_mtok: float = 15.0,      # claude-sonnet-4-6 output
        cache_read_per_mtok: float = 0.30,  # 90% off input
        cache_write_per_mtok: float = 3.75, # 25% on top of input
    ) -> float:
        """Rough USD estimate using Sonnet 4.6 list prices. Override per model."""
        return (
            self.input_tokens * input_per_mtok / 1_000_000
            + self.output_tokens * output_per_mtok / 1_000_000
            + self.cache_read_tokens * cache_read_per_mtok / 1_000_000
            + self.cache_creation_tokens * cache_write_per_mtok / 1_000_000
        )


class LLMPolicy:
    """Anthropic-SDK-compatible policy. Caches predictions by state hash;
    batches multiple states per API call when used through `next_token_probs_batch`.

    Real usage:
        from anthropic import Anthropic
        policy = LLMPolicy(["1", "x", "y", "E"], client=Anthropic(),
                           model="claude-sonnet-4-6", target_hint="x*y")

    Test usage:
        policy = LLMPolicy(["1", "x", "y", "E"], client=_MockLLMClient(...))
    """

    def __init__(
        self,
        vocab: Sequence[str],
        *,
        client: Optional[LLMClientProtocol] = None,
        model: str = "claude-sonnet-4-6",
        system_prompt: Optional[str] = None,
        target_hint: str = "",
        batch_size: int = 8,
        cache: bool = True,
        max_response_tokens: int = 80,
        prompt_cache: bool = True,
    ) -> None:
        if not vocab:
            raise ValueError("vocab must be non-empty")
        if EML_TOKEN not in vocab:
            raise ValueError(f"vocab must include {EML_TOKEN!r}")
        self.vocab = list(vocab)
        self.client = client  # caller is responsible for instantiating Anthropic()
        self.model = model
        self.target_hint = target_hint
        self.batch_size = max(1, batch_size)
        self._cache: dict[tuple, dict[str, float]] = {} if cache else {}
        self._caching_on = cache
        self._max_response_tokens = max_response_tokens
        self.stats = LLMPolicyStats()
        self._system_text = (system_prompt or DEFAULT_SYSTEM).format(
            vocab=", ".join(repr(t) for t in self.vocab)
        )
        self._prompt_cache = prompt_cache
        # Anthropic SDK accepts `system` either as a string or as a list of
        # content blocks (used for cache_control). The blocks form is needed
        # for prompt caching of the long system prefix.
        if prompt_cache:
            self._system: Any = [{
                "type": "text",
                "text": self._system_text,
                "cache_control": {"type": "ephemeral"},
            }]
        else:
            self._system = self._system_text

    @classmethod
    def from_env(
        cls,
        vocab: Sequence[str],
        *,
        model: str = "claude-sonnet-4-6",
        **kwargs: Any,
    ) -> "LLMPolicy":
        """Construct an LLMPolicy backed by anthropic.Anthropic() reading
        ANTHROPIC_API_KEY from the environment."""
        return cls(vocab, client=make_anthropic_client(), model=model, **kwargs)

    # ----- Single-state interface (matches Policy protocol) -----

    def next_token_probs(self, state: Any) -> dict[str, float]:
        results = self.next_token_probs_batch([state])
        return results[0]

    def next_token_probs_batch(self, states: Sequence[Any]) -> list[dict[str, float]]:
        """Batch entry point. Caches by state-hash; returns one dist per input state.

        Performs *within-batch* dedup: if the same state appears multiple times
        in `states`, the API is queried once and the result is fanned out.
        """
        out: list[Optional[dict[str, float]]] = [None] * len(states)
        key_to_positions: dict[tuple, list[int]] = {}
        unique_to_query: list[tuple[tuple, Any]] = []
        for i, s in enumerate(states):
            key = state_cache_key(s, self.target_hint)
            cached = self._cache.get(key) if self._caching_on else None
            if cached is not None:
                self.stats.cache_hits += 1
                out[i] = cached
                continue
            if key in key_to_positions:
                self.stats.cache_hits += 1   # within-batch repeat
                key_to_positions[key].append(i)
                continue
            key_to_positions[key] = [i]
            unique_to_query.append((key, s))

        for start in range(0, len(unique_to_query), self.batch_size):
            sub = unique_to_query[start:start + self.batch_size]
            sub_keys = [k for k, _ in sub]
            sub_states = [s for _, s in sub]
            distributions = self._query_llm(sub_states)
            for key, dist in zip(sub_keys, distributions):
                for pos in key_to_positions[key]:
                    out[pos] = dist
                if self._caching_on:
                    self._cache[key] = dist

        return [d if d is not None else _uniform(self.vocab) for d in out]

    # ----- LLM IO -----

    def _query_llm(self, states: Sequence[Any]) -> list[dict[str, float]]:
        if self.client is None:
            return [_uniform(self.vocab) for _ in states]
        user_msg = self._format_batch_request(states)
        # Anthropic Sonnet 4.6 doesn't allow assistant-prefill, so we force
        # structured output via the tool-use API: define a `record_weights`
        # tool with the exact JSON schema we need, then force `tool_choice`
        # to that tool. The model must produce a tool_use block with the
        # correct shape.
        tool = self._build_weights_tool(len(states))
        try:
            resp = self.client.messages_create(
                model=self.model,
                max_tokens=self._max_response_tokens,
                system=self._system,
                messages=[{"role": "user", "content": user_msg}],
                tools=[tool],
                tool_choice={"type": "tool", "name": tool["name"]},
            )
        except TypeError:
            # Older clients / mock without tools support — fall back to raw text.
            try:
                resp = self.client.messages_create(
                    model=self.model,
                    max_tokens=self._max_response_tokens,
                    system=self._system,
                    messages=[{"role": "user", "content": user_msg}],
                )
            except Exception as e:
                self.stats.api_errors += 1
                self.stats.last_error = f"{type(e).__name__}: {e}"
                return [_uniform(self.vocab) for _ in states]
        except Exception as e:
            self.stats.api_errors += 1
            self.stats.last_error = f"{type(e).__name__}: {e}"
            return [_uniform(self.vocab) for _ in states]
        self.stats.api_calls += 1
        self.stats.total_states_queried += len(states)
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self.stats.input_tokens += getattr(usage, "input_tokens", 0) or 0
            self.stats.output_tokens += getattr(usage, "output_tokens", 0) or 0
            self.stats.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
            self.stats.cache_creation_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0
        # Tool-use response: extract the structured input directly, no parsing risk.
        tool_input = _extract_tool_input(resp)
        if tool_input is not None:
            return self._convert_tool_input(tool_input, len(states))
        # Fallback: parse plain text (mocks / non-tool backends).
        text = _extract_text_content(resp)
        return self._parse_batch_response(text, len(states))

    def _build_weights_tool(self, n_states: int) -> dict[str, Any]:
        token_props = {t: {"type": "number", "minimum": 0} for t in self.vocab}
        if n_states == 1:
            schema = {
                "type": "object",
                "properties": token_props,
                "required": list(self.vocab),
                "additionalProperties": False,
            }
            description = (
                "Record the next-RPN-token weights for the single partial state. "
                "Each weight must be a non-negative number; higher = more likely."
            )
        else:
            schema = {
                "type": "object",
                "properties": {
                    "weights": {
                        "type": "array",
                        "minItems": n_states,
                        "maxItems": n_states,
                        "items": {
                            "type": "object",
                            "properties": token_props,
                            "required": list(self.vocab),
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["weights"],
                "additionalProperties": False,
            }
            description = (
                f"Record next-RPN-token weights for each of the {n_states} partial "
                "states, in input order."
            )
        return {
            "name": "record_weights",
            "description": description,
            "input_schema": schema,
        }

    def _convert_tool_input(
        self, tool_input: Any, n_expected: int
    ) -> list[dict[str, float]]:
        if n_expected == 1:
            if isinstance(tool_input, dict):
                return [self._normalize_weights(tool_input)]
            self.stats.parse_failures += 1
            return [_uniform(self.vocab)]
        items = (
            tool_input.get("weights") if isinstance(tool_input, dict) else None
        )
        if not isinstance(items, list) or len(items) != n_expected:
            self.stats.parse_failures += 1
            return [_uniform(self.vocab) for _ in range(n_expected)]
        return [self._normalize_weights(it) for it in items]

    def _normalize_weights(self, weights: Any) -> dict[str, float]:
        if not isinstance(weights, dict):
            return _uniform(self.vocab)
        cleaned = {t: max(float(weights.get(t, 0) or 0), 0.0) for t in self.vocab}
        total = sum(cleaned.values())
        if total <= 0:
            return _uniform(self.vocab)
        return {k: v / total for k, v in cleaned.items()}

    def _format_batch_request(self, states: Sequence[Any]) -> str:
        if len(states) == 1:
            return render_state(states[0], hint=self.target_hint)
        body = "\n\n".join(
            f"### State {i}\n{render_state(s, hint=self.target_hint)}"
            for i, s in enumerate(states)
        )
        return (
            f"You are given {len(states)} partial states. Output a JSON array "
            f"of length {len(states)}, where element i is the next-token "
            f"distribution for State i (same JSON object format as the system "
            f"instructions describe).\n\n{body}"
        )

    def _parse_batch_response(self, text: str, n_expected: int) -> list[dict[str, float]]:
        if n_expected == 1:
            return [parse_response(text, self.vocab)]
        try:
            arr = json.loads(text.strip())
            if isinstance(arr, list) and len(arr) == n_expected:
                return [parse_response(json.dumps(item), self.vocab) for item in arr]
        except json.JSONDecodeError:
            pass
        # Try to extract repeated JSON objects
        objs = list(_JSON_OBJECT_RE.finditer(text))
        if len(objs) == n_expected:
            return [parse_response(m.group(0), self.vocab) for m in objs]
        self.stats.parse_failures += 1
        return [_uniform(self.vocab) for _ in range(n_expected)]


class _AnthropicAdapter:
    """Adapts `anthropic.Anthropic` to `LLMClientProtocol`.

    The real SDK exposes `client.messages.create(...)` while our protocol uses
    a flat `messages_create(...)` to dodge nested-attribute Protocol quirks.
    """

    def __init__(self, client: Any) -> None:
        self._client = client

    def messages_create(self, **kwargs: Any) -> Any:
        return self._client.messages.create(**kwargs)


def make_anthropic_client(api_key: Optional[str] = None) -> _AnthropicAdapter:
    """Construct an LLMClientProtocol-compatible wrapper around anthropic.Anthropic.

    `api_key` defaults to the standard `ANTHROPIC_API_KEY` env var (handled by the
    SDK itself). Raises ImportError if the SDK isn't installed.
    """
    from anthropic import Anthropic
    return _AnthropicAdapter(Anthropic(api_key=api_key) if api_key else Anthropic())


def _extract_text_content(response: Any) -> str:
    """Robustly extract text from an Anthropic response. Handles both the
    real SDK (response.content[0].text) and a plain string returned by mock
    clients."""
    if isinstance(response, str):
        return response
    content = getattr(response, "content", None)
    if isinstance(content, list) and content:
        for block in content:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                return text
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                return block["text"]
    text_attr = getattr(response, "text", None)
    if isinstance(text_attr, str):
        return text_attr
    return ""


def _extract_tool_input(response: Any) -> Optional[dict[str, Any]]:
    """Pull the `input` dict from the first tool_use block in the response.
    Returns None if there is no tool block (e.g. the mock client just
    returned text)."""
    content = getattr(response, "content", None)
    if not isinstance(content, list):
        return None
    for block in content:
        block_type = getattr(block, "type", None) or (
            block.get("type") if isinstance(block, dict) else None
        )
        if block_type != "tool_use":
            continue
        tool_input = getattr(block, "input", None)
        if tool_input is None and isinstance(block, dict):
            tool_input = block.get("input")
        if isinstance(tool_input, dict):
            return tool_input
    return None


# ----- Mock client used by tests ------------------------------------------

@dataclass
class _MockLLMClient:
    """Drop-in replacement for anthropic.Anthropic in tests.

    `responder` takes the user-message text and returns a fake response string.
    """
    responder: Any  # callable(str) -> str
    calls: list[dict[str, Any]] = field(default_factory=list)

    def messages_create(self, *, model: str, max_tokens: int, system: str,
                        messages: list[dict[str, Any]]) -> str:
        user_text = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        self.calls.append({
            "model": model, "max_tokens": max_tokens,
            "system": system, "user": user_text,
        })
        return self.responder(user_text)
