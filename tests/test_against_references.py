"""Independent cross-checks: our optimal values and gradient descent against SciPy (BFGS) and, for quadratics, CVXPY."""
import numpy as np
import pytest
import cvxpy as cp
from scipy.optimize import minimize

from convexproofs import make_quadratic, make_logistic, gradient_descent


@pytest.mark.parametrize("seed", range(5))
def test_quadratic_optimum_matches_scipy_and_cvxpy(seed):
    rng = np.random.default_rng(seed)
    p = make_quadratic(rng, dim=8, cond=50.0)
    res = minimize(p.f, np.zeros(p.dim), jac=p.grad, method="BFGS", options={"gtol": 1e-12})
    assert abs(res.fun - p.f_star) < 1e-9
    # CVXPY: recover Q, b from the gradient (grad(x) = Qx - b)
    b = -p.grad(np.zeros(p.dim))
    Q = np.column_stack([p.grad(e) + b for e in np.eye(p.dim)])
    x = cp.Variable(p.dim)
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(Q)) - b @ x))
    prob.solve()
    assert abs(prob.value - p.f_star) < 1e-6


@pytest.mark.parametrize("seed", range(5))
def test_logistic_optimum_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    p = make_logistic(rng, n=120, dim=6, mu=1e-2)
    res = minimize(p.f, np.zeros(p.dim), jac=p.grad, method="BFGS", options={"gtol": 1e-12})
    assert abs(res.fun - p.f_star) < 1e-9
    assert np.linalg.norm(p.grad(p.x_star)) < 1e-10


@pytest.mark.parametrize("seed", range(3))
def test_gradient_descent_reaches_the_optimum(seed):
    rng = np.random.default_rng(seed)
    p = make_quadratic(rng, dim=6, cond=20.0)
    xs = gradient_descent(p, np.zeros(p.dim), 1.0 / p.L, iters=5000)
    assert p.f(xs[-1]) - p.f_star < 1e-8
