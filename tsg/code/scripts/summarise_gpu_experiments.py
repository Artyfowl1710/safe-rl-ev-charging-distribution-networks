"""Summarise the three GPU experiments.  Usage:  python scripts/summarise_gpu_experiments.py results/gpu_exp   (prints plain-text tables, writes SUMMARY.txt)"""
import json, glob, os, sys, re
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results/gpu_exp"
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def day_arr(d):                                   # (seeds, days) per-day cost of the proposed policy behind the QP
    return np.array([v["qp"]["per_day"] for v in d["pathwise"].values()])

def boot(diff, n=4000, seed=0):                   # day-level paired bootstrap of mean difference
    r = np.random.default_rng(seed); idx = r.integers(0, len(diff), (n, len(diff))); m = diff[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

P("== 1. Extended fixed-penalty Lagrangian grid (then exact QP) vs the proposed residual policy ==")
P("world | lambda | n seeds | Lagrangian cost | proposed cost | proposed vs Lagrangian % [95% day-level CI]")
for f in sorted(glob.glob(f"{root}/lag/*.json")):
    d = json.load(open(f)); w = os.path.basename(f)[:-5]
    if "baselines" not in d or "lagrangian_penalty" not in d["baselines"]: P(w, "INCOMPLETE"); continue
    prop = day_arr(d).mean(0); L = d["baselines"]["lagrangian_penalty"]; groups = {}
    for k, v in L.items(): groups.setdefault(v["variant"], []).append(np.array(v["then_qp"]["per_day"]))
    for var, arrs in sorted(groups.items(), key=lambda kv: float(kv[0].replace("fixed", "") or 0) if kv[0].startswith("fixed") else 9e9):
        lm = np.mean(arrs, 0); diff = prop - lm; lo, hi = boot(diff)
        P(f"{w} | {var} | {len(arrs)} | {lm.mean():.1f} | {prop.mean():.1f} | {100*diff.mean()/lm.mean():+.2f}% [{100*lo/lm.mean():+.2f}, {100*hi/lm.mean():+.2f}]")

P("\n== 2. Policy trained on noisy believed departures (retrained) ==")
P("world | train/eval sigma (15-min steps) | draw seed | ref cost | policy cost | vs ref % | seeds | violation rate (max over seeds)")
for f in sorted(glob.glob(f"{root}/deptrain/*.json")):
    d = json.load(open(f)); w = os.path.basename(f)[:-5]
    if "pathwise_summary" not in d: P(w, "INCOMPLETE"); continue
    c = d["config"]; pv = [v["qp"] for v in d["pathwise"].values()]
    P(f"{w} | {c['train_dep_noise']}/{c['dep_noise']} | {c['dep_noise_seed']} | {d['reference']['mean']:.1f} | {np.mean([p['mean'] for p in pv]):.1f} | {100*d['pathwise_summary']['rel_mean']:+.2f}% | {len(pv)} | {100*max(p['viol_step_rate'] for p in pv):.2f}%")

P("\n== 3. Unserved-energy price c_unmet (policy retrained at each price; reference retuned) ==")
P("world | c_unmet | ref cost | policy cost | vs ref % | served frac policy | served frac ref | violation rate")
for f in sorted(glob.glob(f"{root}/unmet/*.json")):
    d = json.load(open(f)); w = os.path.basename(f)[:-5]
    if "pathwise_summary" not in d: P(w, "INCOMPLETE"); continue
    pv = [v["qp"] for v in d["pathwise"].values()]
    P(f"{w} | {d['config']['c_unmet']} | {d['reference']['mean']:.1f} | {np.mean([p['mean'] for p in pv]):.1f} | {100*d['pathwise_summary']['rel_mean']:+.2f}% | {100*np.mean([p['served'] for p in pv]):.1f} | {100*d['reference']['served']:.1f} | {100*max(p['viol_step_rate'] for p in pv):.2f}%")

P("\n== 4. Retraining on another retail tariff (reference retuned on that tariff) ==")
P("world | tariff | ref cost | policy cost | vs ref % | days better | violation rate (max) | demand-charge change | energy-charge change")
for f in sorted(glob.glob(f"{root}/tariff/*.json")):
    d = json.load(open(f)); w = os.path.basename(f)[:-5]
    if "pathwise_summary" not in d: P(w, "INCOMPLETE"); continue
    pv = [v["qp"] for v in d["pathwise"].values()]; rt = d["reference"].get("terms", {}); pt = {k: np.mean([p["terms"][k] for p in pv]) for k in rt} if rt and "terms" in pv[0] else {}
    dd = f"{pt['cost_demand']-rt['cost_demand']:+.1f}" if pt else "n/a"; ee = f"{pt['cost_energy']-rt['cost_energy']:+.1f}" if pt else "n/a"
    P(f"{w} | {d['config']['price_source']} | {d['reference']['mean']:.1f} | {np.mean([p['mean'] for p in pv]):.1f} | {100*d['pathwise_summary']['rel_mean']:+.2f}% | {d['pathwise_summary']['seed_avg_vs_ref']['days_better']}/20 | {max(p['viol_step_rate'] for p in pv):.4f} | {dd} | {ee}")

P("\n== 5. Per-day refinement of saved policies through the twin: self = FORESIGHT bound (realised day), recent = causal (5 earlier days) ==")
P("world | mode | ref cost | refined policy cost | vs ref % | violation rate (max)")
for f in sorted(glob.glob(f"{root}/refine/*.json")):
    d = json.load(open(f)); w = os.path.basename(f)[:-5]
    if "pathwise_summary" not in d: P(w, "INCOMPLETE"); continue
    pv = [v["qp"] for v in d["pathwise"].values()]
    P(f"{w} | {d['config']['refine_mode']} | {d['reference']['mean']:.1f} | {np.mean([p['mean'] for p in pv]):.1f} | {100*d['pathwise_summary']['rel_mean']:+.2f}% | {max(p['viol_step_rate'] for p in pv):.4f}")

P("\n== 6. Re-runs of contaminated / missing CPU results (eval-only on saved policies) ==")
P("file | reference rule | ref cost | policy cost | vs ref % | violation-step rate policy / reference")
for f in sorted(glob.glob(f"{root}/fixrerun/*.json")):
    d = json.load(open(f)); w = os.path.basename(f)[:-5]
    if "pathwise_summary" not in d: P(w, "INCOMPLETE or non-pathwise file (extra2: see file)"); continue
    pv = [v["qp"] for v in d["pathwise"].values()]
    P(f"{w} | {d.get('ref_kind')} | {d['reference']['mean']:.1f} | {np.mean([p['mean'] for p in pv]):.1f} | {100*d['pathwise_summary']['rel_mean']:+.2f}% | {100*np.mean([p['viol_step_rate'] for p in pv]):.2f}% / {100*d['reference'].get('viol_step_rate', 0):.2f}%")
open(os.path.join(root, "SUMMARY.txt"), "w").write("\n".join(out))
