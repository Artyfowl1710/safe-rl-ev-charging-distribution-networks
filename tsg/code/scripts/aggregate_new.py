"""Aggregate the JSON outputs of scripts/e2e_pathwise.py (+ gor_diagnostic.py) into Markdown and LaTeX tables.
    PYTHONPATH=. python scripts/aggregate_new.py --dir docs/study_new --out docs/study_new/tables"""
import argparse, glob, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="docs/study_new"); ap.add_argument("--out", default="docs/study_new/tables"); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
runs = {}
for f in sorted(glob.glob(os.path.join(a.dir, "e2e_*.json"))):
    try: runs[os.path.basename(f)[4:-5]] = json.load(open(f))
    except Exception as e: print("skip", f, e)
md, tex = [], []
# ---- Table A: pathwise vs reference, seeds
md.append("| run | seeds | ref cost | learned cost (seed mean) | rel. change mean±SD | min..max | seed-avg paired CI95 | Wilcoxon p | viol |\n|---|---|---|---|---|---|---|---|---|")
tex.append("\\begin{tabular}{lrrrrr}\\toprule run & seeds & ref & learned & rel.~\\% (mean$\\pm$SD) & p \\\\ \\midrule")
for k, r in runs.items():
    s = r.get("pathwise_summary"); 
    if not s: continue
    pw = r["pathwise"]; lc = np.mean([v["qp"]["mean"] for v in pw.values()]); viol = max(v["qp"]["viol"] for v in pw.values()); sa = s["seed_avg_vs_ref"]
    md.append(f"| {k} | {s['n_seeds']} | {r['reference']['mean']:.1f} | {lc:.1f} | {100*s['rel_mean']:+.2f}±{100*s['rel_sd']:.2f}% | {100*s['rel_min']:+.2f}..{100*s['rel_max']:+.2f}% | [{100*sa['ci95'][0]/r['reference']['mean']:+.2f}, {100*sa['ci95'][1]/r['reference']['mean']:+.2f}]% | {sa.get('wilcoxon_p', float('nan')):.3g} | {viol:.3g} |")
    k_tex = k.replace("_", r"\_")
    tex.append(f"{k_tex} & {s['n_seeds']} & {r['reference']['mean']:.1f} & {lc:.1f} & {100*s['rel_mean']:+.2f}$\\pm${100*s['rel_sd']:.2f} & {sa.get('wilcoxon_p', float('nan')):.3g} \\\\")
tex.append("\\bottomrule\\end{tabular}")
# ---- Table B: certificate
md.append("\n| run | alpha | policy | AC-violation step rate | infeasible-step rate | violations NOT explained by infeasibility | joint bound | within bound | ACI miss(any) | audit counterexamples | F0 idle-infeasible | raw V within bound |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for k, r in runs.items():
    for al, d in r.get("certificate", {}).items():
        for pol, x in d.items():
            md.append(f"| {k} | {al} | {pol} | {x['empirical_violation_step_rate']:.4f} | {x.get('infeasible_step_rate', float('nan')):.4f} | {x.get('violation_not_infeasible_rate', float('nan')):.4f} | {x['aci']['bound_joint']:.4f} | {x['within_bound']} | {x['aci']['miss_any']:.4f} | {x.get('audit', {}).get('counterexamples', 'n/a')} | {x.get('audit', {}).get('F0_idle_infeasible_rate', float('nan')):.4f} | {x.get('raw_within_bound', 'n/a')} |")
# ---- Table B2: certificate controls (no margin / static margin) vs ACI
md.append("\n| run | control | AC-violation step rate | cost |\n|---|---|---|---|")
for k, r in runs.items():
    for name, x in r.get("certificate_controls", {}).items(): md.append(f"| {k} | {name} | {x['empirical_violation_step_rate']:.4f} | {x['cost_mean']:.1f} |")
# ---- Table D: head-to-head baselines
md.append("\n| run | method | cost | vs ref | violating-step rate | served |\n|---|---|---|---|---|---|")
for k, r in runs.items():
    B = r.get("baselines")
    if not B: continue
    md.append(f"| {k} | reference (+QP) | {r['reference']['mean']:.1f} | 0 | {r['reference'].get('viol_step_rate', float('nan')):.4f} | {r['reference']['served']:.3f} |")
    for nm, x in B.items():
        if nm in ("lagrangian_penalty", "td3_soft_penalty"):
            groups = {}
            for kk, d in x.items(): groups.setdefault(kk.split("_seed")[0] if nm == "lagrangian_penalty" else "td3", []).append(d)
            for g, ds in groups.items():
                for mode in ("raw", "then_qp"):
                    v = [d[mode] for d in ds if mode in d]
                    if not v: continue
                    note = " [violating: cost NOT comparable]" if mode == "raw" and np.mean([q["viol_step_rate"] for q in v]) > 0.001 else ""
                    md.append(f"| {k} | {nm.split('_')[0]} {g} ({mode}), {len(v)} seeds{note} | {np.mean([q['mean'] for q in v]):.1f} | {100*np.mean([q['vs_ref']['rel'] for q in v]):+.2f}% | {np.mean([q['viol_step_rate'] for q in v]):.4f} | {np.mean([q['served'] for q in v]):.3f} |")
        else:
            note = " [grid-independent: identical on every feeder by construction]" if nm == "reference_raw_no_qp" else (" [violating: cost NOT comparable]" if x["viol_step_rate"] > 0.001 and "no_qp" in nm else "")
            md.append(f"| {k} | {nm}{note} | {x['mean']:.1f} | {100*x['vs_ref']['rel']:+.2f}% | {x['viol_step_rate']:.4f} | {x['served']:.3f} |")
    pw = r.get("pathwise_summary")
    if pw: md.append(f"| {k} | OURS (pathwise + QP + margin) | {np.mean([v['qp']['mean'] for v in r['pathwise'].values()]):.1f} | {100*pw['rel_mean']:+.2f}% | {np.mean([v['qp']['viol_step_rate'] for v in r['pathwise'].values()]):.4f} | {np.mean([v['qp']['served'] for v in r['pathwise'].values()]):.3f} |")
# ---- Figure: cost vs violation frontier
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, max(1, sum(1 for r in runs.values() if r.get("baselines"))), figsize=(5 * max(1, sum(1 for r in runs.values() if r.get("baselines"))), 3.6), squeeze=False)
    j = 0
    for k, r in runs.items():
        B = r.get("baselines")
        if not B: continue
        ax = axs[0][j]; j += 1; pts = {"reference+QP": (r["reference"]["mean"], r["reference"].get("viol_step_rate", 0))}
        for nm, x in B.items():
            if nm in ("lagrangian_penalty", "td3_soft_penalty"):
                for mode in ("raw", "then_qp"): pts[f"{nm[:4]} {mode}"] = (np.mean([d[mode]["mean"] for d in x.values()]), np.mean([d[mode]["viol_step_rate"] for d in x.values()]))
            else: pts[nm] = (x["mean"], x["viol_step_rate"])
        pw = r.get("pathwise")
        if pw: pts["ours"] = (np.mean([v["qp"]["mean"] for v in pw.values()]), np.mean([v["qp"]["viol_step_rate"] for v in pw.values()]))
        for nm, (c, v) in pts.items(): ax.scatter(c, v, s=40); ax.annotate(nm, (c, v), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("mean daily cost"); ax.set_ylabel("exact-AC violating-step rate"); ax.set_title(k, fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(a.out + "_frontier.pdf"); fig.savefig(a.out + "_frontier.png", dpi=160)
except Exception as e: print("figure skipped:", e)
# ---- Table C: GOR
g = os.path.join(a.dir, "gor.json")
if os.path.exists(g):
    G = json.load(open(g)); md.append("\n| feeder | restoration | GOR radial | mean gain | sigma_max |\n|---|---|---|---|---|")
    for fn, d in G.items():
        if not isinstance(d, dict): continue
        for m, x in d["summary"].items(): md.append(f"| {fn} | {m} | {x['gor_radial']['mean']:.4f} | {x['mean_gain']['mean']:.3f} | {x['sigma_max']['mean']:.3f} |")
open(a.out + ".md", "w").write("\n".join(md)); open(a.out + ".tex", "w").write("\n".join(tex)); print("\n".join(md)); print("wrote", a.out + ".md/.tex")
