"""IEEE TSG improvement: evaluate the saved policies on ADDITIONAL held-out days (evaluation only, no training).

Extra days are drawn from the ACN dates that were NOT used for training, testing, margin calibration or
world-model fitting of the saved policies (the world is rebuilt with the paper's default split, then the
excluded sets are removed).  Reports, per world, the seed-averaged paired difference learned-vs-reference on
(a) the original 20 test days (sanity check against the archived JSON) and (b) the new days, with day-level
bootstrap intervals and better/worse counts.

Usage (from the code root):
  python scripts/imp_tsg_extra_days_eval.py --feeder ieee33 --site caltech --nextra 40 --out results/imp/tsg_extra_ieee33_caltech.json
"""
import argparse, datetime as dt, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pifsrl import harness
from pifsrl.harness import list_acn_dates, extract_day  # re-exported by harness

ap = argparse.ArgumentParser()
ap.add_argument("--feeder", default="ieee33"); ap.add_argument("--site", default="jpl")
ap.add_argument("--nextra", type=int, default=40); ap.add_argument("--nseeds", type=int, default=10)
ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--batch", type=int, default=1, help="1 = the paper's first extra batch; 2 = a second, disjoint batch of fresh days")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
t0 = time.time()
W = harness.build(a.feeder, a.site, nseeds=a.nseeds, threads=a.threads,
                  load_policies=f"policies/{a.feeder}_{a.site}", require_saved_policies=True)
used = set(W.DTR) | set(W.DTE) | set(W.D_cal) | set(W.D_wm)
alld = [d for d in list_acn_dates(f"data/{a.site}_local_sessions.csv", a.site) if dt.date.fromisoformat(d).weekday() < 5]
free = [d for d in alld if d not in used]
extra = [free[i] for i in sorted(set(np.linspace(0, len(free) - 1, min(a.nextra, len(free))).astype(int)))]
if a.batch == 2:   # drop batch 1, then draw a fresh evenly spaced batch from the remaining unused days
    b1 = set(extra); free2 = [d for d in free if d not in b1]
    extra = [free2[i] for i in sorted(set(np.linspace(0, len(free2) - 1, min(a.nextra, len(free2))).astype(int)))]
    assert not (set(extra) & b1)
assert not (set(extra) & used), "leakage: extra days overlap training/test/calibration days"
mv, ms = W.agent._margin("v"), W.agent._margin("s")

def evaluate(days, seeds, D):
    W.DTE, W.te_seeds, W.D_te = days, seeds, D
    ref, _ = W.run("ref", "test")
    pol = [W.run("learned", "test", seed_idx=s)[0] for s in range(a.nseeds)]
    return np.array(ref["per_day_cost"]), np.array([p["per_day_cost"] for p in pol]), np.array(ref["per_day_served"]), np.array([p["per_day_served"] for p in pol]), np.array(ref["per_day_viol_rate"]), np.array([p["per_day_viol_rate"] for p in pol])

def summarise(ref, pol, rs, ps, rv, pv, rng):
    m = pol.mean(0); d = m - ref; n = len(d)
    bs = np.array([ref[i].sum() for i in (rng.integers(0, n, n) for _ in range(a.boot))])
    rel = np.array([(m[i] - ref[i]).sum() / ref[i].sum() for i in (rng.integers(0, n, n) for _ in range(a.boot))])
    seed_rel = (pol.mean(1) - ref.mean()) / ref.mean()
    return {"n_days": n, "ref_cost_mean": float(ref.mean()), "learned_cost_mean": float(m.mean()),
            "rel_change_pct": float(100 * (m.mean() - ref.mean()) / ref.mean()),
            "day_bootstrap_95_pct": [float(100 * np.percentile(rel, 2.5)), float(100 * np.percentile(rel, 97.5))],
            "seed_rel_change_pct_min_max": [float(100 * seed_rel.min()), float(100 * seed_rel.max())],
            "days_better": int((d < -1e-6).sum()), "days_worse": int((d > 1e-6).sum()),
            "served_ref": float(rs.mean()), "served_learned": float(ps.mean()),
            "viol_rate_ref": float(rv.mean()), "viol_rate_learned": float(pv.mean())}

rng = np.random.default_rng(0)
orig = (W.DTE, W.te_seeds, W.D_te)
res = {"world": f"{a.feeder}_{a.site}", "extra_days": extra, "n_excluded_days": len(used)}
if a.batch == 1: res["original_test_days"] = summarise(*evaluate(*orig), rng)
seeds = list(range(5000, 5000 + len(extra)))
D = [extract_day(W.env, W.fbase, s, date=d, margin_v=mv, margin_s=ms) for s, d in zip(seeds, extra)]
_ev = evaluate(extra, seeds, D)
res["extra_held_out_days"] = summarise(*_ev, rng)
res["per_day_ref"] = _ev[0].tolist(); res["per_day_learned_seedmean"] = _ev[1].mean(0).tolist()
res["notes"] = ("QP + static conformal margin deployment, no ACI; sanity check: original-days reference cost should match the archived JSON "
                "'reference.mean'. Extra days are disjoint from train/test/calibration/world-model days. Evaluation only.")
res["elapsed_s"] = round(time.time() - t0)
args_out = a.out; args_out.parent.mkdir(parents=True, exist_ok=True); args_out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("original_test_days", "extra_held_out_days") if k in res}, indent=1))
