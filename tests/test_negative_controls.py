"""A test suite that cannot fail proves nothing.  These tests check that the harness
DOES detect wrong statements, including the mistake made in a hand-written draft."""
import numpy as np

from convexproofs import make_quadratic, make_logistic
from test_proof_steps import problems


def worst_slack(fn, n_seeds=25, n_points=20):
    """Smallest slack found over many random instances (negative = a violation was found)."""
    worst = np.inf
    for seed in range(n_seeds):
        rng = np.random.default_rng(9000 + seed)
        for p in problems(seed):
            for _ in range(n_points):
                x = rng.standard_normal(p.dim) * 3
                worst = min(worst, fn(p, x, rng))
    return worst


def test_step1_fails_when_step_size_is_too_large():
    # t = 3/L is outside the proof's assumption t <= 1/L (indeed > 2/L): the decrease can fail.
    from convexproofs import checks
    assert worst_slack(lambda p, x, rng: checks.check_step1(p, x, 3.0 / p.L)) < -1e-6


def test_draft_mistake_f_x_le_fstar_minus_t_gsq_is_false():
    # Hand-written draft claimed  f(x) <= f* - t ||g||^2.  Since f(x) >= f*, this is false.
    def slack(p, x, rng):
        t = 1.0 / p.L
        g = p.grad(x)
        return (p.f_star - t * (g @ g)) - p.f(x)
    assert worst_slack(slack) < -1e-6


def test_correct_replacement_f_x_le_fstar_plus_inner_product_holds():
    # Correct version, from Fact B with y = x*:  f(x) <= f* + <g, x - x*>.
    def slack(p, x, rng):
        g = p.grad(x)
        return (p.f_star + g @ (x - p.x_star)) - p.f(x)
    assert worst_slack(slack) >= -1e-8


def test_draft_mistake_replacing_x_star_minus_x_by_minus_tg_is_false():
    # Draft wrote  f(x*) >= f(x) + <g, -t g>  (used x+ - x in place of x* - x).
    # This is a statement about f(x+) vs f(x), and it fails to give the needed bound:
    # check that it does NOT imply the true Step-2 inequality, i.e. the two disagree.
    def slack(p, x, rng):
        t = 1.0 / p.L
        g = p.grad(x)
        wrong_rhs = p.f(x) - t * (g @ g)       # f(x) + <g, -t g>
        return p.f_star - wrong_rhs            # claimed:  f* >= f(x) - t||g||^2
    # f* >= f(x) - t||g||^2 is false whenever f(x) is far above f* and g is small
    assert worst_slack(slack) < -1e-6
