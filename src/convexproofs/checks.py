"""One function per inequality (or identity) used in the proofs.

Convention: every `check_*` returns the SLACK = (right side) - (left side) of the
statement 'left <= right'.  A correct proof step has slack >= 0 up to rounding error.
For identities the function returns |left - right|, which should be ~0.

The numbering follows the handwritten proofs (notes/handwritten-proofs.pdf):
  Fact A, Fact B, Step 1, Step 2, Step 3 (identity + result), Step 4, Step 5,
  and the accelerated-gradient steps (one-step lemma, energy decrease, theorem).
"""
import numpy as np

from .problems import Problem


# ---------------------------------------------------------------- the two facts
def check_fact_A(p: Problem, x, y):
    """f(y) <= f(x) + <grad f(x), y-x> + L/2 ||y-x||^2."""
    d = y - x
    return p.f(x) + p.grad(x) @ d + 0.5 * p.L * d @ d - p.f(y)


def check_fact_B(p: Problem, x, y):
    """f(y) >= f(x) + <grad f(x), y-x>   (returned as slack = f(y) - tangent)."""
    return p.f(y) - (p.f(x) + p.grad(x) @ (y - x))


# ------------------------------------------------------------ gradient descent
def check_step1(p: Problem, x, t):
    """f(x+) <= f(x) - (t/2)||g||^2   for 0 < t <= 1/L."""
    g = p.grad(x)
    xp = x - t * g
    return p.f(x) - 0.5 * t * (g @ g) - p.f(xp)


def check_step2(p: Problem, x, t):
    """f(x+) - f* <= <g, x - x*> - (t/2)||g||^2."""
    g = p.grad(x)
    xp = x - t * g
    return g @ (x - p.x_star) - 0.5 * t * (g @ g) - (p.f(xp) - p.f_star)


def check_step3_identity(p: Problem, x, t):
    """<g, x-x*> = 1/(2t) (||x-x*||^2 - ||x+-x*||^2) + (t/2)||g||^2   (equality)."""
    g = p.grad(x)
    xp = x - t * g
    lhs = g @ (x - p.x_star)
    rhs = (np.sum((x - p.x_star) ** 2) - np.sum((xp - p.x_star) ** 2)) / (2 * t) + 0.5 * t * (g @ g)
    return abs(lhs - rhs)


def check_step3(p: Problem, x, t):
    """f(x+) - f* <= 1/(2t) (||x-x*||^2 - ||x+-x*||^2)."""
    g = p.grad(x)
    xp = x - t * g
    rhs = (np.sum((x - p.x_star) ** 2) - np.sum((xp - p.x_star) ** 2)) / (2 * t)
    return rhs - (p.f(xp) - p.f_star)


def check_step4(p: Problem, xs, t):
    """sum_{i=1}^k (f(x_i)-f*) <= (1/2t)(||x_0-x*||^2 - ||x_k-x*||^2) <= ||x_0-x*||^2/(2t).
    Returns the smaller of the two slacks."""
    k = len(xs) - 1
    total = sum(p.f(xs[i]) - p.f_star for i in range(1, k + 1))
    d0 = np.sum((xs[0] - p.x_star) ** 2)
    dk = np.sum((xs[-1] - p.x_star) ** 2)
    return min((d0 - dk) / (2 * t) - total, d0 / (2 * t) - (d0 - dk) / (2 * t))


def check_step5_theorem(p: Problem, xs, t):
    """f(x_k) - f* <= ||x_0-x*||^2 / (2 t k)  for the LAST iterate."""
    k = len(xs) - 1
    d0 = np.sum((xs[0] - p.x_star) ** 2)
    return d0 / (2 * t * k) - (p.f(xs[-1]) - p.f_star)


def check_monotone(p: Problem, xs):
    """f(x_k) is non-increasing along gradient descent (used in Step 5).
    Returns the smallest decrease f(x_{i-1}) - f(x_i)."""
    return min(p.f(xs[i - 1]) - p.f(xs[i]) for i in range(1, len(xs)))


# ------------------------------------------------------- accelerated gradient
def check_agd_one_step_lemma(p: Problem, y, t, z):
    """For x+ = y - t grad f(y) and ANY point z:
        f(x+) <= f(z) + <grad f(y), y - z> - (t/2)||grad f(y)||^2."""
    g = p.grad(y)
    xp = y - t * g
    return p.f(z) + g @ (y - z) - 0.5 * t * (g @ g) - p.f(xp)


def check_agd_energy(p: Problem, xs, vs, t):
    """Energy E_k = (k+1)^2/4 (f(x_k)-f*) + ||v_k-x*||^2/(2t) is non-increasing.
    Returns the smallest decrease E_{k-1} - E_k over k = 2..K."""
    def E(k):
        return (k + 1) ** 2 / 4 * (p.f(xs[k]) - p.f_star) + np.sum((vs[k] - p.x_star) ** 2) / (2 * t)
    K = len(xs) - 1
    return min(E(k - 1) - E(k) for k in range(2, K + 1))


def check_agd_first_energy(p: Problem, xs, vs, t):
    """E_1 <= ||x_0 - x*||^2 / (2t)."""
    E1 = (2 ** 2) / 4 * (p.f(xs[1]) - p.f_star) + np.sum((vs[1] - p.x_star) ** 2) / (2 * t)
    return np.sum((xs[0] - p.x_star) ** 2) / (2 * t) - E1


def check_agd_theorem(p: Problem, xs, t):
    """f(x_k) - f* <= 2 ||x_0-x*||^2 / (t (k+1)^2)."""
    k = len(xs) - 1
    d0 = np.sum((xs[0] - p.x_star) ** 2)
    return 2 * d0 / (t * (k + 1) ** 2) - (p.f(xs[-1]) - p.f_star)
