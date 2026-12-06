"""Worst-case bound versus observed error for gradient descent (GD) and accelerated gradient (AGD).

For each problem we run both methods with step t = 1/L and record
    observed error   f(x_k) - f*
    proved bound     GD:  ||x0-x*||^2 / (2 t k)      AGD:  2 ||x0-x*||^2 / (t (k+1)^2)
and report the ratio bound / observed ("how loose is the guarantee").
Ratios are only reported while the observed error is above 1e-12 (above rounding noise).
Writes results.csv and figures to experiments/out/.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from convexproofs import make_quadratic, make_logistic, gradient_descent, accelerated_gradient, Problem  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
KS = [10, 50, 100, 200]
K = 200


def diag_problem():
    """The 2-D function from the report: f(u) = 1/2 (u1^2 + 10 u2^2), L = 10, x* = 0."""
    Q = np.diag([1.0, 10.0])
    return Problem("diag(1,10)", 2, lambda x: 0.5 * x @ Q @ x, lambda x: Q @ x, 10.0, np.zeros(2), 0.0)


def run(p, x0):
    t = 1.0 / p.L
    d0 = float(np.sum((x0 - p.x_star) ** 2))
    gd = gradient_descent(p, x0, t, K)
    ag, _, _ = accelerated_gradient(p, x0, t, K)
    ks = np.arange(1, K + 1)
    return dict(
        ks=ks,
        gd=np.array([p.f(gd[k]) - p.f_star for k in ks]),
        ag=np.array([p.f(ag[k]) - p.f_star for k in ks]),
        gd_bound=d0 / (2 * t * ks),
        ag_bound=2 * d0 / (t * (ks + 1) ** 2),
    )


def main():
    rng = np.random.default_rng(0)
    cases = [(diag_problem(), np.array([4.0, 1.2]))]
    for cond in (10.0, 100.0, 1000.0):
        p = make_quadratic(rng, dim=30, cond=cond)
        cases.append((p, rng.standard_normal(p.dim) * 3))
    p = make_logistic(rng, n=300, dim=20, mu=1e-3)
    cases.append((p, np.zeros(p.dim)))

    rows = []
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 3.6), sharey=False)
    for ax, (p, x0) in zip(axes, cases):
        r = run(p, x0)
        for name, obs, bnd in (("GD", r["gd"], r["gd_bound"]), ("AGD", r["ag"], r["ag_bound"])):
            for k in KS:
                o = obs[k - 1]
                rows.append(dict(problem=p.name, L=p.L, method=name, k=k, observed=o, bound=bnd[k - 1],
                                 ratio=(bnd[k - 1] / o) if o > 1e-12 else float("nan")))
        ax.loglog(r["ks"], r["gd_bound"], "r--", label="GD bound")
        ax.loglog(r["ks"], np.maximum(r["gd"], 1e-16), "r-", label="GD observed")
        ax.loglog(r["ks"], r["ag_bound"], "b--", label="AGD bound")
        ax.loglog(r["ks"], np.maximum(r["ag"], 1e-16), "b-", label="AGD observed")
        ax.set_title(p.name, fontsize=9)
        ax.set_xlabel("iteration k")
        ax.set_ylim(1e-14, None)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("f(x_k) - f*")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "worst_case_vs_observed.png", dpi=150)

    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for row in rows:
        print(f"{row['problem']:34s} {row['method']:3s} k={row['k']:3d} observed={row['observed']:.3e} "
              f"bound={row['bound']:.3e} ratio={row['ratio']:.3g}")

    # data for the LaTeX sheet (diag problem only)
    r = run(*cases[0])
    np.savetxt(OUT / "diag_series.csv", np.column_stack([r["ks"], r["gd"], r["ag"], r["gd_bound"], r["ag_bound"]]),
               delimiter=",", header="k,gd,agd,gd_bound,agd_bound", comments="")


if __name__ == "__main__":
    main()
