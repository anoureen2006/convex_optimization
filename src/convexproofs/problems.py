"""Test problems: convex, L-smooth, with a known minimizer.

Every problem exposes
    f(x), grad(x)        function value and gradient
    L                    a valid smoothness constant (gradient is L-Lipschitz)
    x_star, f_star       a minimizer and the optimal value (computed to machine precision)
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Problem:
    name: str
    dim: int
    f: Callable[[np.ndarray], float]
    grad: Callable[[np.ndarray], np.ndarray]
    L: float
    x_star: np.ndarray
    f_star: float


def make_quadratic(rng: np.random.Generator, dim: int = 20, cond: float = 100.0) -> Problem:
    """f(x) = 1/2 x^T Q x - b^T x with Q positive definite, eigenvalues in [1, cond].

    Here L = lambda_max(Q) exactly, and x* = Q^{-1} b.
    """
    U, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigs = np.logspace(0.0, np.log10(cond), dim)
    Q = (U * eigs) @ U.T
    Q = 0.5 * (Q + Q.T)
    b = rng.standard_normal(dim)
    x_star = np.linalg.solve(Q, b)

    def f(x):
        return 0.5 * x @ Q @ x - b @ x

    def grad(x):
        return Q @ x - b

    return Problem(f"quadratic(dim={dim},cond={cond:g})", dim, f, grad,
                   float(eigs.max()), x_star, float(f(x_star)))


def make_logistic(rng: np.random.Generator, n: int = 200, dim: int = 10, mu: float = 1e-2) -> Problem:
    """L2-regularised logistic regression.

    f(w) = (1/n) sum_i log(1 + exp(-y_i x_i^T w)) + (mu/2) ||w||^2.
    The Hessian is X^T diag(s(1-s)) X / n + mu I with s(1-s) <= 1/4, hence
    L = lambda_max(X^T X) / (4 n) + mu.
    The minimizer exists because of the regulariser and is found by Newton's method.
    """
    X = rng.standard_normal((n, dim))
    w_true = rng.standard_normal(dim)
    y = np.sign(X @ w_true + 0.5 * rng.standard_normal(n))
    y[y == 0] = 1.0

    def f(w):
        m = y * (X @ w)
        return float(np.mean(np.logaddexp(0.0, -m)) + 0.5 * mu * w @ w)

    def sigmoid(z):
        return 0.5 * (1.0 + np.tanh(0.5 * z))

    def grad(w):
        m = y * (X @ w)
        return -(X.T @ (y * sigmoid(-m))) / n + mu * w

    L = float(np.linalg.eigvalsh(X.T @ X)[-1] / (4 * n) + mu)

    w = np.zeros(dim)
    for _ in range(100):  # Newton's method, converges quadratically
        m = y * (X @ w)
        s = sigmoid(m)
        H = (X.T * (s * (1 - s))) @ X / n + mu * np.eye(dim)
        step = np.linalg.solve(H, grad(w))
        w = w - step
        if np.linalg.norm(step) < 1e-15:
            break

    return Problem(f"logistic(n={n},dim={dim},mu={mu:g})", dim, f, grad, L, w, f(w))
