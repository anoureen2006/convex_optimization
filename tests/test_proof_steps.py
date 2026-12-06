"""Randomised verification of every inequality in the gradient-descent proof.

A step is 'verified' if its slack is >= -TOL on every random instance.
TOL is a relative rounding tolerance, not a fudge factor: the true slack of a
correct inequality is non-negative, so a violation larger than TOL means the
inequality (or its implementation) is wrong.
"""
import numpy as np
import pytest

from convexproofs import make_quadratic, make_logistic, gradient_descent, gradient_descent_backtracking
from convexproofs import checks

SEEDS = range(25)


def problems(seed):
    rng = np.random.default_rng(seed)
    yield make_quadratic(rng, dim=int(rng.integers(2, 30)), cond=float(10 ** rng.uniform(0, 4)))
    yield make_logistic(rng, n=int(rng.integers(30, 300)), dim=int(rng.integers(2, 15)),
                        mu=float(10 ** rng.uniform(-3, -1)))


def tol(*scales):
    return 1e-8 * (1.0 + max(abs(s) for s in scales))


@pytest.mark.parametrize("seed", SEEDS)
def test_fact_A_and_B(seed):
    rng = np.random.default_rng(1000 + seed)
    for p in problems(seed):
        for _ in range(20):
            x, y = rng.standard_normal(p.dim) * 3, rng.standard_normal(p.dim) * 3
            assert checks.check_fact_A(p, x, y) >= -tol(p.f(x), p.f(y))
            assert checks.check_fact_B(p, x, y) >= -tol(p.f(x), p.f(y))


@pytest.mark.parametrize("seed", SEEDS)
def test_steps_1_to_3_single_step(seed):
    rng = np.random.default_rng(2000 + seed)
    for p in problems(seed):
        for _ in range(20):
            x = rng.standard_normal(p.dim) * 3
            t = rng.uniform(0.05, 1.0) / p.L          # any 0 < t <= 1/L
            s = tol(p.f(x), p.f_star)
            assert checks.check_step1(p, x, t) >= -s
            assert checks.check_step2(p, x, t) >= -s
            assert checks.check_step3_identity(p, x, t) <= 1e-7 * (1 + abs(p.grad(x) @ (x - p.x_star)))
            assert checks.check_step3(p, x, t) >= -s


@pytest.mark.parametrize("seed", SEEDS)
def test_steps_4_and_5_along_a_run(seed):
    rng = np.random.default_rng(3000 + seed)
    for p in problems(seed):
        x0 = rng.standard_normal(p.dim) * 3
        for t in (1.0 / p.L, 0.5 / p.L):
            xs = gradient_descent(p, x0, t, iters=200)
            for k in (1, 2, 5, 20, 100, 200):
                s = tol(p.f(x0), p.f_star)
                assert checks.check_step4(p, xs[: k + 1], t) >= -s
                assert checks.check_step5_theorem(p, xs[: k + 1], t) >= -s
            assert checks.check_monotone(p, xs) >= -1e-10 * (1 + abs(p.f(x0)))


@pytest.mark.parametrize("seed", SEEDS)
def test_backtracking_terminates_and_bound_with_t_min(seed):
    rng = np.random.default_rng(4000 + seed)
    t_hat, beta = 5.0, 0.5
    for p in problems(seed):
        x0 = rng.standard_normal(p.dim) * 3
        xs, ts = gradient_descent_backtracking(p, x0, t_hat, beta, iters=100)
        t_min_theory = min(t_hat, beta / p.L)
        assert min(ts) >= t_min_theory - 1e-15           # accepted step never below min(t_hat, beta/L)
        k = len(xs) - 1
        d0 = np.sum((x0 - p.x_star) ** 2)
        bound = d0 / (2 * min(ts) * k)                   # bound with the smallest accepted step
        assert p.f(xs[-1]) - p.f_star <= bound + tol(p.f(x0), p.f_star)
