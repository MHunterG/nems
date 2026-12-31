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


def sum_logs(a, b):
    """ln(a)+ln(b) for Rinf, a>=1 and b>0. b=0 gives -inf when a>1."""
    return F(L(L(a)), X(N(b)))


def square(t, *, extended=False):
    """All-real square construction using g(t)^2 - exp(t)*(exp(t)-2t)."""
    g = G(t)
    b = L(g)
    twice = sum_logs(g, g) if extended else D(b, F(L(F(b, g)), g))
    return D(twice, X(plus_log(t, D(b, t))))


def product_logs(x, y, *, extended=False):
    """Logs of the four positive factors of (exp x - Gx)(exp y - Gy)."""
    gx, gy = G(x), G(y)
    bx = L(gx)
    return (
        plus_log(x, X(y)),
        sum_logs(gx, gy) if extended else D(bx, F(L(F(bx, gx)), gy)),
        plus_log(x, gy),
        plus_log(y, gx),
    )


def positive_pair(a, b):
    """exp(a)+exp(b)+exp(e)-2e > 1, enabling a second real logarithm."""
    return D(a, D(ONE, D(X(ONE), D(ONE, X(b)))))


def ratio(p, q, den):
    """(p-q)/den, for p>1, q>1 and den>0."""
    return D(F(L(L(p)), den), X(F(L(L(q)), den)))


def real_div(x, y, *, extended=False):
    a, b, c, d = product_logs(x, y, extended=extended)
    return ratio(positive_pair(a, b), positive_pair(c, d), square(y, extended=extended))


def reciprocal(x, *, extended=False):
    def offset(u):
        return D(X(ONE), D(ONE, u))

    return ratio(offset(X(x)), offset(G(x)), square(x, extended=extended))


def cancel_on_positive(word, *variables):
    # This rewrite is allowed here only for inputs with a proven positive domain.
    for t in variables:
        word = word.replace(X(L(t)), t)
    return word


def pair_minus(a, b):
    return D(a, D(L(ONE), X(b)))


def product(x, y, *, extended=False):
    a, b, c, d = product_logs(x, y, extended=extended)
    return D(L(pair_minus(a, b)), pair_minus(c, d))


def power(x, y, *, extended=False):
    return cancel_on_positive(X(product(y, L(x), extended=extended)), x)


def norm_ext(x, y):
    def parts(v):
        g = G(v)
        return sum_logs(g, g), plus_log(v, D(L(g), v))

    a, c = parts(x)
    b, d = parts(y)
    return D(L(pair_minus(a, b)), pair_minus(c, d))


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


# Q=e-exp(e)<0. Im(SHIFT)=-pi and Log(NORMALIZER)=-SHIFT.
SHIFT = F(ONE, F(ONE, X(X(X(ONE)))))
NORMALIZER = D(D(L(ONE), X(ONE)), ONE)  # Q / exp(e)


def shifted(z):
    return F(L(SHIFT), z)


def undo_shift(v):
    return F(exponent_arg(mul(MINUS_ONE, v)), NORMALIZER)


def principal_log(z):
    """Strict C, excluding z=0. The shifted logarithm never vanishes."""
    return undo_shift(shifted(z))


def sub(u, v):
    """u - Log(exp(v)) for finite inputs in Cinf, fusing exp with its parent."""
    return D(u[:-2] if u.endswith("1E") else L(u), v)


def rotate(z, w, op):
    """Make the troublesome multiple of 2*pi*i real before subtraction."""
    b = mul(ROT, sub(w, w))
    a = mul(ROT, sub(z if op == "diff" else mul(NEG_ONE_EXT, z), w))
    numerator = sub(a, b)
    if op == "sum":
        # F(1,i*pi) = F(L(F(1,-i*pi)), -1), including the exact cut.
        divisor = F(L(F(ONE, ROT)), NEG_ONE_EXT)
        return X(D(L(divisor), F(ONE, numerator)))
    return div(numerator, {"diff": ROT, "mean": TWO_I_PI}[op])


# Table 10, strict C. Only the argument of the outer exponential is needed.
NEG_HALF = "1111111EEE1EE11E1EEE11E1E1EEE1E"


def exponent_arg(word):
    """Expose the input of an existing exp so its final node can be fused."""
    if not word.endswith("1E"):
        raise ValueError("expected an exponential")
    return word[:-2]


def decode(signal):
    """Map -i*pi to 0 and -3*i*pi to 1 without taking Log(0)."""
    return D(exponent_arg(NEG_HALF), div(signal, TWO_I_PI))


def zero_flag(x):
    """On x>=0 the lower boundary -pi occurs only when x=0."""
    arg = D(L(L(SHIFT)), x)
    signal = F(L(F(arg, MINUS_ONE)), X(X(arg)))
    return decode(signal)


def guarded(x):
    delta = zero_flag(x)
    return delta, plus_log(x, X(delta))


def closed_root(x):
    delta, z = guarded(x)
    argument = D(exponent_arg(div(SHIFT, TWO)), div(shifted(z), TWO))
    return D(argument, delta)


def complex_power_arg(x, y):
    u = shifted(x)
    v = D(L(SHIFT), y)
    # u*v - SHIFT*(u-y) = y*ln(x). Each factor has nonzero imaginary part.
    return D(exponent_arg(mul(u, v)), mul(SHIFT, D(L(u), y)))


def closed_power(x, y):
    delta, z = guarded(x)
    return D(complex_power_arg(z, y), delta)


def extended_magnitude(x, y, t):
    """|x-y| from one copy of (x-y)^2, with exp(t) >= |x-y|."""
    g = G(y)
    a = plus_log(x, X(g))
    b = plus_log(x, X(plus_log(x, X(D(L(g), y)))))
    d2 = D(sum_logs(a, a), X(plus_log(y, b)))
    return X(D(F(L(t), TWO), X(log_half(F(t, d2)))))


def extended_power(x, y):
    """Rinf. r=max(x,y)>0, m=r-y>=0. Only three occurrences of the maximum."""
    g = G(y)
    t = plus_log(x, g)
    magnitude = extended_magnitude(x, y, t)
    twice_max = plus_log(x, X(plus_log(y, X(magnitude))))
    log_r = log_half(twice_max)
    r = X(log_r)
    m = D(log_r, y)
    # y*exp(t) - r*(exp(t)-ln x) + m*(exp(t)-ln r) = y*ln x for x>0.
    correction = D(sum_logs(F(t, r), m), X(F(L(t), X(N(g)))))
    return X(D(plus_log(y, X(t)), D(sum_logs(F(t, x), r), correction)))


def strict_inverse(t):
    return X(D(L(shifted(t)), SHIFT))


def shield(t):
    return F(L(MINUS_I_PI), t)


def cut_signal(t, inv):
    """c - Log(t) - Log(1/t), where c=-i*pi. Returns c or 3c."""
    return F(L(shield(t)), inv)


def one_signal(w):
    # exp(c-Log(w)) is -1/w. The first sign is positive only for real w>0.
    first = cut_signal(mul(MINUS_ONE, w), X(shield(w)))
    # The ratio is either 1 or 3. Subtracting e keeps the sign.
    sign = D(exponent_arg(div(first, MINUS_I_PI)), X(ONE))
    # c*(c-Log w) lies on the negative real ray iff |w|=1.
    joint = mul(sign, mul(MINUS_I_PI, shield(w)))
    return cut_signal(joint, strict_inverse(joint))


def sign_at_one(w):
    return sub(TWO, div(one_signal(w), MINUS_I_PI))


def complex_base(z, w):
    """Log(w)/Log(z) in strict C. z != 0,1 and w != 0, including w=1."""
    delta = decode(one_signal(w))
    log_z = principal_log(z)
    half = div(log_z, TWO)
    addend = sub(half, mul(sign_at_one(w), half))
    numerator = undo_shift(sub(shifted(w), addend))
    return D(sub(shifted(log_z), shifted(numerator)), delta)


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
        Witness("power_c", 11, "C", "x>0, y real", 193, X(complex_power_arg(x, y))),
        Witness("square_ext", 11, "Rinf", "x real", 79, square(x, extended=True)),
        Witness(
            "inverse_ext",
            11,
            "Rinf",
            "x real, nonzero",
            273,
            reciprocal(x, extended=True),
        ),
        Witness(
            "divide_ext",
            11,
            "Rinf",
            "x,y real, y!=0",
            867,
            real_div(x, y, extended=True),
        ),
        Witness(
            "multiply_ext", 11, "Rinf", "x,y real", 143, product(x, y, extended=True)
        ),
        Witness(
            "logbase_ext",
            11,
            "Rinf",
            "x,y>0, x!=1",
            1599,
            cancel_on_positive(real_div(L(y), L(x), extended=True), x, y),
        ),
        Witness(
            "power_ext", 11, "Rinf", "x>0, y real", 193, power(x, y, extended=True)
        ),
        Witness("norm_ext", 11, "Rinf", "x,y real", 187, norm_ext(x, y)),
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
