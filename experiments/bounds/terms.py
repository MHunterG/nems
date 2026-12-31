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


# Boundary-inclusive witnesses. C here is STRICT complex arithmetic.
# The strict +i*pi term uses the same winding as TWO_I_PI.
I_PI_STRICT = "11111E1E1EEEE11111111E1E1EEEE1E1E1EEE1EE11E1EEE"


def exponent_arg(word):
    """Expose the input of an existing exp so its final node can be fused."""
    if not word.endswith("1E"):
        raise ValueError("expected an exponential")
    return word[:-2]


def zero_flag(x):
    """1 at zero and 0 on the positive real axis, with no infinities."""

    def scale(c):
        return X(D(L(L(c)), x))

    u = scale(I_PI_STRICT)
    sign_half = div(L(X(u)), scale(TWO_I_PI))
    return D(exponent_arg(div(ONE, TWO)), sign_half)


def guarded(x):
    delta = zero_flag(x)
    return delta, plus_log(x, X(delta))


def closed_root(x):
    delta, z = guarded(x)
    c = MINUS_I_PI
    u = F(L(c), z)
    argument = D(exponent_arg(div(c, TWO)), div(u, TWO))
    return D(argument, delta)


def closed_power(x, y):
    delta, z = guarded(x)
    c = MINUS_I_PI
    u = F(L(c), z)
    v = D(L(c), y)
    # u*v - c*(u-y) = y*ln(z). Every factor has nonzero imaginary part.
    argument = D(exponent_arg(mul(u, v)), mul(c, D(L(u), y)))
    return D(argument, delta)


def extended_power(x, y):
    """Rinf only. r=max(x,y)>0 and m=r-y>=0 on the requested domain."""
    magnitude = real_root(square(D(L(x), y)))
    twice_max = plus_log(x, X(plus_log(y, X(magnitude))))
    log_r = log_half(twice_max)
    r = X(log_r)
    m = D(log_r, y)

    def reciprocal_nonnegative(t):
        return X(N(t))

    def scaled(t, b):
        return F(L(L(F(t, t))), reciprocal_nonnegative(b))

    # exp(scaled(r,m)) - m*exp(r) = -m*ln(r), including m=0.
    correction = D(scaled(r, m), X(F(log_r, reciprocal_nonnegative(m))))
    return X(D(plus_log(x, r), D(scaled(x, r), correction)))


NEG_TWO = "1111111EEE1EE11EEE1EE11E1EE"


def strict_inverse(t):
    # TableChecks.invC, from the author's finite-complex reciprocal.
    shift = F(ONE, F(ONE, X(X(X(ONE)))))
    return X(D(L(F(L(shift), t)), shift))


def shield(t):
    # The imaginary part of -i*pi - Log(t) is strictly negative.
    return F(L(MINUS_I_PI), t)


def ray(t):
    """+1 on the negative real ray and -1 elsewhere (t is nonzero)."""
    return X(sub(div(shield(t), TWO), div(shield(strict_inverse(t)), NEG_TWO)))


def sign_at_one(w):
    positive_ray = ray(mul(MINUS_ONE, w))
    unit_circle = ray(mul(MINUS_I_PI, shield(w)))
    return ray(sub(positive_ray, sub(ONE, unit_circle)))


def complex_base(z, w):
    """Log(w)/Log(z) in strict C. z != 0,1 and w != 0, including w=1."""
    sign = sign_at_one(w)
    delta = D(exponent_arg(div(ONE, TWO)), div(sign, TWO))
    half = div(principal_log(z), TWO)
    quarter = div(half, TWO)
    piece = sub(quarter, mul(sign, quarter))
    offset = sub(div(MINUS_I_PI, NEG_TWO), piece)
    numerator = sub(div(shield(w), NEG_TWO), offset)
    # Both arguments are now nonzero. The shifted quotient avoids any
    # exceptional nonzero denominator, even when half = exp(e).
    return D(sub(shield(half), shield(numerator)), delta)


@dataclass(frozen=True)
class Witness:
    name: str
    table: int
    sem: str
    domain: str
    previous: int | None
    rpn: str

    @property
    def k(self):
        return len(self.rpn)


def pi_witnesses(extended=False):
    """Table 10. The shared shift h = 2e - i*pi is built from -exp(-e)."""
    sem, suffix = ("Cinf", "_ext") if extended else ("C", "")
    c = ROT if extended else MINUS_I_PI
    e = X(ONE)
    gap = F(e, e)  # exp(e) - 1
    ratio_log = N(X(F(ONE, gap))) if extended else D(L(L(gap)), e)
    h = F(ONE, F(ratio_log, e))
    angle = log_half(h)  # exp(angle) = h/2
    ln_pi = D(ONE, F(angle, c))
    pi = X(ln_pi)
    minus_pi = X(D(angle, F(ONE, c)))
    return [
        Witness(name + suffix, 10, sem, "const", old, word)
        for name, old, word in [
            ("pi", 91 if extended else 97, pi),
            ("minus_pi", 91 if extended else 97, minus_pi),
            ("ln_pi", 89 if extended else 95, ln_pi),
            ("exp_pi", 93 if extended else 99, X(pi)),
        ]
    ]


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
        Witness("root_at_zero", 11, "C", "x>=0", 556645, closed_root(x)),
        Witness("power_at_zero", 11, "C", "x>0 or x=0<y", 1396101, closed_power(x, y)),
        Witness(
            "power_at_zero_ext", 11, "Rinf", "x>0 or x=0<y", 85903, extended_power(x, y)
        ),
        Witness(
            "complex_base",
            12,
            "C",
            "z,w complex, z!=0,1 and w!=0",
            None,
            complex_base(x, y),
        ),
        *pi_witnesses(),
        *pi_witnesses(extended=True),
    ]


def export(out):
    w = csv.writer(out, delimiter="\t", lineterminator="\n")
    w.writerow(["name", "table", "sem", "domain", "previous", "K", "saved", "rpn"])
    for r in witnesses():
        w.writerow(
            [
                r.name,
                r.table,
                r.sem,
                r.domain,
                r.previous if r.previous is not None else "open",
                r.k,
                r.previous - r.k if r.previous is not None else "",
                r.rpn,
            ]
        )


if __name__ == "__main__":
    export(sys.stdout)
