# Convex optimization from first principles

This is a self-directed project. I taught myself convex optimization from Boyd and Vandenberghe's
*Convex Optimization* (mainly Chapter 9) and from the CMU 10-725 lectures by Ryan Tibshirani. I wanted to find out
whether I actually understood what I had read, so I did three things:

1. **I proved the convergence rates by hand.** Gradient descent converges at rate O(1/k) and Nesterov's accelerated
   gradient converges at rate O(1/k^2), for a convex function with a Lipschitz gradient. I followed the proofs from
   the lectures and wrote every step out myself. My handwritten notes are in `notes/handwritten-proofs.pdf`.
2. **I implemented both methods from scratch** in NumPy, plus backtracking line search.
3. **I tested my proofs with code.** Each inequality I used in a proof is a small function in
   `src/convexproofs/checks.py`. The tests check it on thousands of random convex problems (quadratics and
   logistic regression). If I had written a false inequality, the tests should fail.




## What is proved

For `f` convex and differentiable, with an `L`-Lipschitz gradient and a minimizer `x*`:

| method | step size | guarantee |
|---|---|---|
| gradient descent | `t <= 1/L` | `f(x_k) - f* <= ||x_0 - x*||^2 / (2 t k)` |
| gradient descent with backtracking | start `t_hat`, shrink by `beta` | the same bound with `t_min = min(t_hat, beta/L)` |
| accelerated gradient | `t <= 1/L`, `theta_k = 2/(k+1)` | `f(x_k) - f* <= 2 ||x_0 - x*||^2 / (t (k+1)^2)` |

## How the tests work

Every inequality in a proof becomes a function that returns its *slack*: the right side minus the left side. A correct
step has slack `>= 0`. The tests draw random problems and check this.

* `tests/test_proof_steps.py` and `tests/test_agd.py` check every step of both proofs.
* `tests/test_negative_controls.py` checks that the tests can **fail**: a step size larger than the proof allows, and
  the wrong line from my first draft. A test suite that cannot fail proves nothing.
* `tests/test_against_references.py` compares my optimal values with SciPy (BFGS) and CVXPY.

Passing tests is evidence that an inequality holds on the problems I tried. It is not a proof. The proofs are in my notes.

One thing the tests taught me: near machine precision, the backtracking test compares function values that differ only
by rounding noise, and the step size shrinks toward zero. I added a small rounding allowance (explained in
`algorithms.py`).

## Results: how loose are the guarantees?

`experiments/worst_case_vs_observed.py` runs both methods with `t = 1/L` on five problems and prints
`proved bound / observed error`. Values at iteration 100:

| problem | gradient descent | accelerated gradient |
|---|---|---|
| 2-D quadratic, `L = 10` | 1.5e8 | 1.1e8 |
| quadratic, dim 30, condition number 10 | 5.3e10 | 2.5e8 |
| quadratic, dim 30, condition number 100 | 79 | 666 |
| quadratic, dim 30, condition number 1000 | 25 | 113 |
| logistic regression (n=300, dim 20, mu=1e-3) | 27 | 449 |

What I see (one random instance per problem, one seed, so this is an observation and not a general claim):

* On well-conditioned problems the real error falls much faster than the `1/k` and `1/k^2` bounds, so the bounds are
  very pessimistic.
* On the ill-conditioned quadratic, the gradient descent bound is within a factor of about 16 to 28 of the real error
  for iterations 10 to 200. Here the worst case is nearly reached.
* The comparison between the two methods is not uniform: on the two best-conditioned problems the accelerated bound is
  slightly tighter, on the three harder ones it is looser, even though accelerated gradient reaches a smaller error.

The full numbers are in `experiments/out/results.csv` and the picture is `experiments/out/worst_case_vs_observed.png`.

## Run it

```bash
pip install -r requirements.txt
pip install -e .
pytest                                          # runs all the proof-step checks
python experiments/worst_case_vs_observed.py    # writes experiments/out/
```

## Limitations

* Only unconstrained, smooth, convex problems. No strongly convex rate, no stochastic gradients, no proximal term.
* Backtracking is covered for gradient descent only, not for the accelerated method.
* The experiments use step `t = 1/L` and one random instance per problem type.


## References

* S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004. Chapter 9 for gradient
  descent and backtracking line search.
* CMU 10-725 Convex Optimization, lectures by Ryan Tibshirani: the gradient descent lecture, and the lecture on
  acceleration (my notes follow the proof in G. Gordon and R. Tibshirani, 10-725 Fall 2012, Lecture 9 notes).
  

