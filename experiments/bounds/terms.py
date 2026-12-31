"""Expand constructions to flat RPN. No extra leaves or shared nodes.

Based on Odrzywołek, arXiv:2603.21852v3, Appendices A, B and Tables 10–12.
See README.md for algebra, domains, provenance and semantics.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass

ONE = "1"


def F(a, b):
    return a + b + "E"


def X(a):
    return F(a, ONE)


def L(t):
    """ln on positive reals. In complex arithmetic exp(L(t))=t for finite t!=0."""
    return F(ONE, X(F(ONE, t)))


def D(a, b):
    """exp(a) - b when b is real and finite."""
    return F(a, X(b))


def G(t):
    return D(t, t)


def plus_log(t, v):
    """t + ln(v) in strict real arithmetic, v>0."""
    return D(t, F(L(G(t)), v))


def square(t):
    """All-real square construction using g(t)^2 - exp(t)*(exp(t)-2t)."""
    g = G(t)
    b = L(g)
    twice = D(b, F(L(F(b, g)), g))
    return D(twice, X(plus_log(t, D(b, t))))


def product_logs(x, y):
    """Logs of the four positive factors of (exp x - Gx)(exp y - Gy)."""
    gx, gy = G(x), G(y)
    bx = L(gx)
    return (
        plus_log(x, X(y)),
        D(bx, F(L(F(bx, gx)), gy)),
        plus_log(x, gy),
        plus_log(y, gx),
    )


def positive_pair(a, b):
    """exp(a)+exp(b)+exp(e)-2e > 1, enabling a second real logarithm."""
    return D(a, D(ONE, D(X(ONE), D(ONE, X(b)))))


def ratio(p, q, den):
    """(p-q)/den, for p>1, q>1 and den>0."""
    return D(F(L(L(p)), den), X(F(L(L(q)), den)))


def real_div(x, y):
    a, b, c, d = product_logs(x, y)
    return ratio(positive_pair(a, b), positive_pair(c, d), square(y))


def reciprocal(x):
    def offset(u):
        return D(X(ONE), D(ONE, u))

    return ratio(offset(X(x)), offset(G(x)), square(x))


def cancel_on_positive(word, *variables):
    # This rewrite is allowed here only for inputs with a proven positive domain.
    for t in variables:
        word = word.replace(X(L(t)), t)
    return word


def power(x, y):
    def pair(a, b):
        return D(a, D(L(ONE), X(b)))

    a, b, c, d = product_logs(y, L(x))
    return cancel_on_positive(X(D(L(pair(a, b)), pair(c, d))), x)


# Fixed scalar witnesses in Table 10 of the reference.
TWO = "111111EEE1EE11EE1EE"
MINUS_ONE = "11111EEE1EE11E1EE"
MINUS_I_PI = "111111E1E1EEE1EE11E1EEE"
I_PI = "11111E1E1EEEE11111E1EEEE11111E1E1EEEE1E1E1EEE"
TWO_I_PI = "11111E1E1EEEE11111E1E1EEEE1E1EE"
M = "11111E1EEEE"  # -infinity
NEG_ONE_EXT = F(M, X(ONE))
ROT = "111111E1EEEE11E1E1EEE"  # -i*pi in Cinf


def log_half(t):
    """ln(t)-ln(2) for positive t."""
    return D(L(F(ONE, TWO)), F(ONE, t))


def real_root(x):
    return X(D(log_half(x), X(log_half(F(L(x), x)))))


def N(t):
    return F(M, t)


def mul(a, b):
    return X(D(ONE, F(L(F(ONE, a)), b)))


def div(a, b):
    return X(D(L(F(ONE, b)), F(ONE, a)))


def principal_log(z):
    """Strict C, excluding z=0. u has imaginary part in [-2*pi,0)."""
    u = F(L(MINUS_I_PI), z)
    return F(mul(MINUS_ONE, u)[:-2], MINUS_ONE)


def sub(u, v):
    """u - Log(exp(v)) for finite inputs in Cinf, fusing exp with its parent."""
    return D(u[:-2] if u.endswith("1E") else L(u), v)


def rotate(z, w, op):
    """Make the troublesome multiple of 2*pi*i real before subtraction."""
    b = mul(ROT, sub(w, w))
    a = mul(ROT, sub(z if op == "diff" else mul(NEG_ONE_EXT, z), w))
    return div(sub(a, b), {"diff": ROT, "sum": I_PI, "mean": TWO_I_PI}[op])


@dataclass(frozen=True)
class Witness:
    name: str
    table: int
    sem: str
    domain: str
    previous: int
    rpn: str

    @property
    def k(self):
        return len(self.rpn)


def witnesses():
    x, y = "x", "y"
    sx, sy = mul(x, x), mul(y, y)
    return [
        Witness("sqrt", 11, "R", "x>0", 97, real_root(x)),
        Witness("sqrt_zero", 11, "Rinf", "x>=0", 97, real_root(x)),
        Witness("sqrt_positive", 11, "Cinf", "x>0", 97, X(div(L(x), TWO))),
        Witness("sqrt_complex", 12, "Cinf", "z complex", 97, X(N(X(div(N(x), TWO))))),
        Witness("inv", 11, "R", "x real, nonzero", 273, reciprocal(x)),
        Witness("divide", 11, "R", "x,y real, y!=0", 867, real_div(x, y)),
        Witness(
            "logbase",
            11,
            "R",
            "x,y>0, x!=1",
            1599,
            cancel_on_positive(real_div(L(y), L(x)), x, y),
        ),
        Witness("power", 11, "R", "x>0, y real", 193, power(x, y)),
        Witness("norm2", 11, "Cinf", "x,y real", 51, sub(sx, N(X(sy)))),
        Witness("log", 12, "C", "z complex, nonzero", 139, principal_log(x)),
        Witness(
            "one_minus", 12, "Cinf", "z complex", 55, mul(NEG_ONE_EXT, sub(x, ONE))
        ),
        Witness("diff", 12, "Cinf", "z,w complex", 139, rotate(x, y, "diff")),
        Witness("sum", 12, "Cinf", "z,w complex", 199, rotate(x, y, "sum")),
        Witness("mean", 12, "Cinf", "z,w complex", 179, rotate(x, y, "mean")),
        Witness("squares", 12, "Cinf", "z,w complex", 263, rotate(sx, sy, "sum")),
    ]


def export(out):
    w = csv.writer(out, delimiter="\t", lineterminator="\n")
    w.writerow(["name", "table", "sem", "domain", "previous", "K", "saved", "rpn"])
    for r in witnesses():
        w.writerow(
            [r.name, r.table, r.sem, r.domain, r.previous, r.k, r.previous - r.k, r.rpn]
        )


if __name__ == "__main__":
    export(sys.stdout)
