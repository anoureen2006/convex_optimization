"""Verification of the accelerated-gradient proof."""
import numpy as np
import pytest

from convexproofs import make_quadratic, make_logistic, accelerated_gradient
from convexproofs import checks
from test_proof_steps import problems, tol

SEEDS = range(25)


@pytest.mark.parametrize("seed", SEEDS)
def test_one_step_lemma_holds_for_any_z(seed):
    rng = np.random.default_rng(5000 + seed)
    for p in problems(seed):
        for _ in range(20):
            y, z = rng.standard_normal(p.dim) * 3, rng.standard_normal(p.dim) * 3
            t = rng.uniform(0.05, 1.0) / p.L
            assert checks.check_agd_one_step_lemma(p, y, t, z) >= -tol(p.f(y), p.f(z))


@pytest.mark.parametrize("seed", SEEDS)
def test_energy_decreases_and_theorem(seed):
    rng = np.random.default_rng(6000 + seed)
    for p in problems(seed):
        x0 = rng.standard_normal(p.dim) * 3
        t = 1.0 / p.L
        xs, ys, vs = accelerated_gradient(p, x0, t, iters=200)
        s = tol(p.f(x0), p.f_star)
        assert checks.check_agd_first_energy(p, xs, vs, t) >= -s
        assert checks.check_agd_energy(p, xs, vs, t) >= -1e-6 * (1 + abs(p.f(x0)) + np.sum((x0 - p.x_star) ** 2) / t)
        for k in (1, 2, 5, 20, 100, 200):
            assert checks.check_agd_theorem(p, xs[: k + 1], t) >= -s


def test_three_sequence_form_equals_momentum_form():
    """y_k = x_{k-1} + (k-2)/(k+1) (x_{k-1} - x_{k-2}) gives the same iterates."""
    rng = np.random.default_rng(0)
    p = make_quadratic(rng, dim=8, cond=50)
    x0 = rng.standard_normal(8)
    t = 1.0 / p.L
    xs, ys, vs = accelerated_gradient(p, x0, t, iters=60)
    xm = [x0, x0]          # x_{-1} = x_0 by convention
    for k in range(1, 61):
        y = xm[-1] + (k - 2) / (k + 1) * (xm[-1] - xm[-2])
        xm.append(y - t * p.grad(y))
    assert np.allclose(np.array(xs), np.array(xm[1:]), atol=1e-9)
