"""The two algorithms analysed in the report. All return full histories so that
every step of the proofs can be checked afterwards."""
import numpy as np

from .problems import Problem


def gradient_descent(p: Problem, x0, t: float, iters: int):
    """x_i = x_{i-1} - t * grad f(x_{i-1}).  Returns [x_0, ..., x_iters]."""
    xs = [np.array(x0, dtype=float)]
    for _ in range(iters):
        xs.append(xs[-1] - t * p.grad(xs[-1]))
    return xs


def gradient_descent_backtracking(p: Problem, x0, t_hat: float, beta: float, iters: int,
                                  alpha: float = 0.5, rounding: float = 1e-15):
    """Backtracking line search: shrink t by beta until
        f(x - t g) <= f(x) - alpha * t * ||g||^2          (+ a rounding allowance).

    The allowance rounding * (1 + |f(x)|) matters in floating point: once the iterate is
    at machine precision, f(x - t g) and f(x) differ only by rounding noise, so the exact
    test can fail for every t and shrink t forever.  The mathematics (Step 1 of the proof)
    guarantees the test passes for every t <= 1/L, so the allowance never changes
    which steps are accepted in exact arithmetic.
    Returns (iterates, accepted step sizes)."""
    xs = [np.array(x0, dtype=float)]
    ts = []
    for _ in range(iters):
        x = xs[-1]
        g = p.grad(x)
        t = t_hat
        slack = rounding * (1.0 + abs(p.f(x)))
        while p.f(x - t * g) > p.f(x) - alpha * t * (g @ g) + slack:
            t *= beta
        ts.append(t)
        xs.append(x - t * g)
    return xs, ts


def accelerated_gradient(p: Problem, x0, t: float, iters: int):
    """Nesterov acceleration in three-sequence form, theta_k = 2/(k+1):

        y_k = (1 - theta_k) x_{k-1} + theta_k v_{k-1}
        x_k = y_k - t * grad f(y_k)
        v_k = v_{k-1} - (t / theta_k) * grad f(y_k)         (v_0 = x_0)

    This is the same method as the momentum form
        y_k = x_{k-1} + (k-2)/(k+1) * (x_{k-1} - x_{k-2}).
    Returns (xs, ys, vs) with xs[0] = vs[0] = x0 and ys[0] unused (set to x0).
    """
    x0 = np.array(x0, dtype=float)
    xs, ys, vs = [x0], [x0], [x0]
    for k in range(1, iters + 1):
        theta = 2.0 / (k + 1)
        y = (1 - theta) * xs[-1] + theta * vs[-1]
        g = p.grad(y)
        xs.append(y - t * g)
        vs.append(vs[-1] - (t / theta) * g)
        ys.append(y)
    return xs, ys, vs
