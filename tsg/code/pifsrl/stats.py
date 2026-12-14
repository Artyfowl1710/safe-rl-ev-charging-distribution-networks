"""Statistics for the end-to-end experiments.  One place, one definition per quantity, so that the paper's tables can say exactly what was computed.

Units of analysis (they are NOT interchangeable):
  * SEED level   : one number per independently initialised policy (relative cost change of that policy vs the reference, averaged over the test days).
                   Describes training variability.  n = number of seeds.
  * DAY level    : one number per test day (cost of the seed-averaged policy minus the reference cost on that day).  Test days are the units the
                   method is evaluated on and they are shared by all seeds, so seeds are NOT independent replications of the day-level test.
                   n = number of test days.  This is the primary inference for "does the method beat the reference on days it has not seen".
  * CLUSTER      : bootstrap that resamples days AND seeds, so the interval reflects both sources of variability.

Ties: floating-point residue (|diff| < `tol`, default 1e-3 cost units = 0.1 cent/day) is treated as an exact tie.  A Wilcoxon signed-rank test on residue
that happens to have one sign returns the smallest attainable p-value for n days although there is no effect; ties are therefore dropped and, when
every difference is a tie, the test is not run and p = 1 is reported.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

TOL_COST = 1e-3          # cost units (currency/day); differences below this are ties
TOL_REL = 1e-4           # relative change below which a seed is called "no change"


def _boot_ci(x, n_boot=4000, seed=1, stat=np.mean):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = np.array([stat(rng.choice(x, len(x))) for _ in range(n_boot)])
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def paired_day_stats(per_day, ref_day, tol=TOL_COST, n_boot=4000, seed=1):
    """DAY-level paired comparison of one cost vector against the reference (same days)."""
    a, r = np.asarray(per_day, float), np.asarray(ref_day, float)
    d = a - r
    tie = np.abs(d) < tol
    d_eff = np.where(tie, 0.0, d)
    out = {"n_days": int(len(d)), "diff_mean": float(d_eff.mean()), "rel": float(d_eff.mean() / r.mean()), "ci95": _boot_ci(d_eff, n_boot, seed),
           "days_better": int((d_eff < 0).sum()), "days_worse": int((d_eff > 0).sum()), "days_tied": int(tie.sum()), "tol": tol}
    nz = d_eff[d_eff != 0]
    if len(nz) == 0:
        out["wilcoxon_p"], out["wilcoxon_note"] = 1.0, "all differences are ties (|diff|<tol): test not run, p=1"
    elif len(nz) < 6:
        out["wilcoxon_p"], out["wilcoxon_note"] = float(sps.wilcoxon(nz).pvalue), f"only {len(nz)} non-tied days: exact test, low power"
    else:
        out["wilcoxon_p"] = float(sps.wilcoxon(nz).pvalue)
    out["sign_test_p"] = float(sps.binomtest(int((d_eff < 0).sum()), int((d_eff != 0).sum()), 0.5).pvalue) if (d_eff != 0).any() else 1.0
    return out


def seed_level_stats(rels, tol=TOL_REL):
    """SEED-level summary of per-policy relative changes (negative = better).  Includes seeds that did not learn; `n_no_change` reports them."""
    r = np.asarray(rels, float)
    n = len(r)
    out = {"n_seeds": n, "mean": float(r.mean()), "sd": float(r.std(ddof=1)) if n > 1 else float("nan"), "min": float(r.min()), "max": float(r.max()),
           "n_no_change": int((np.abs(r) < tol).sum()), "n_improved": int((r < -tol).sum()), "n_worse": int((r > tol).sum())}
    if n > 1:
        h = sps.t.ppf(0.975, n - 1) * out["sd"] / np.sqrt(n)
        out["ci95_t"] = [float(r.mean() - h), float(r.mean() + h)]
        out["ci95_boot"] = _boot_ci(r)
        nz = r[np.abs(r) >= tol]
        out["learned_only_mean"] = float(nz.mean()) if len(nz) else float("nan")
    return out


def cluster_bootstrap(cost_sd, ref_day, n_boot=4000, seed=2):
    """CLUSTER bootstrap over (seeds x days).  cost_sd: (S, D) per-seed per-day costs; resamples seeds and days with replacement.
    Statistic: mean over resampled seeds and days of the relative improvement of the pooled mean cost vs the reference (negative = better)."""
    c, r = np.asarray(cost_sd, float), np.asarray(ref_day, float)
    S, D = c.shape
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        si, di = rng.integers(0, S, S), rng.integers(0, D, D)
        vals[i] = c[np.ix_(si, di)].mean() / r[di].mean() - 1.0
    return {"mean": float(c.mean() / r.mean() - 1.0), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n_boot": n_boot}


def summarise_pathwise(per_seed_per_day, ref_day):
    """All three levels for a set of seeds.  per_seed_per_day: list of per-day cost lists (one per seed)."""
    C = np.asarray(per_seed_per_day, float)
    ref = np.asarray(ref_day, float)
    rels = [float((c.mean() - ref.mean()) / ref.mean()) for c in C]
    return {"seed_level": seed_level_stats(rels), "day_level_seed_avg": paired_day_stats(C.mean(0), ref), "cluster_bootstrap": cluster_bootstrap(C, ref),
            "definition": "seed_level: n=#seeds, one relative change per policy. day_level_seed_avg: n=#test days, seed-averaged cost vs reference, paired by day. "
                          "cluster_bootstrap: resamples seeds and days. Seeds share the test days, so day-level p-values are NOT independent-replication p-values."}
