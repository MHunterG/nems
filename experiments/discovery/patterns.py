"""Postfix subtrees and first-order rewrite hypotheses with repeated variables."""

from __future__ import annotations

from dataclasses import dataclass

META = "abcd"


def parse(word, *, variables="xy"):
    """Child words are keys in a compact DAG. Tree costs still count every occurrence."""
    parts = {}
    stack = []
    for token in word:
        if token in "1" + variables:
            stack.append(token)
            parts[token] = None
        elif token == "E" and len(stack) >= 2:
            right = stack.pop()
            left = stack.pop()
            node = left + right + "E"
            parts[node] = (left, right)
            stack.append(node)
        else:
            raise ValueError("malformed EML word")
    if len(stack) != 1:
        raise ValueError("incomplete EML word")
    return parts


@dataclass(frozen=True, order=True)
class Rule:
    lhs: str
    rhs: str

    def __post_init__(self):
        parse(self.lhs, variables=META)
        parse(self.rhs, variables=META)
        if set(self.rhs).intersection(META) - set(self.lhs):
            raise ValueError("unbound placeholder")

    def match(self, tree, parts):
        """Match a pattern backwards, binding a hole to one whole subtree."""
        todo = [tree]
        env = {}
        for c in reversed(self.lhs):
            node = todo.pop()
            if c in META:
                if env.setdefault(c, node) != node:
                    return None
            elif c == "1":
                if node != "1":
                    return None
            else:
                if not parts[node]:
                    return None
                todo.extend(parts[node])
        if todo:
            return None
        return "".join(env.get(c, c) for c in self.rhs)

    def apply(self, word, parts):
        for tree in parts:
            if len(tree) < len(self.lhs) or not parts[tree]:
                continue
            new = self.match(tree, parts)
            if new is not None and len(new) < len(tree):
                yield tree, new, word.replace(tree, new)


def abstract(left, right):
    """Lift shared subexpressions into holes. No claim they are freely substitutable."""
    if len(left) <= len(right):
        return
    common = set(parse(left)) & set(parse(right))
    # Keep both the original variable structure and a more general pattern.
    variants = [[]]
    if compound := [s for s in common if len(s) > 1 and set(s) & set("xy")]:
        variants.append(sorted(compound, key=lambda s: (-len(s), s)))
    seen = set()
    for order in variants:
        lhs, rhs = left, right
        for s in order + ["x", "y"]:
            if s not in lhs:
                continue
            occupied = set(lhs) & set(META)
            if len(occupied) >= len(META):
                break
            tag = META[len(occupied)]
            lhs, rhs = lhs.replace(s, tag), rhs.replace(s, tag)
        if len(lhs) == 1 or set(lhs + rhs) & set("xy") or (lhs, rhs) in seen:
            continue
        seen.add((lhs, rhs))
        yield Rule(lhs, rhs)
