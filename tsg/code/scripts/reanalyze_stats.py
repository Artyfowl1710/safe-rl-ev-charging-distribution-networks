"""Re-analysis of EXISTING e2e_*.json results (no re-running): corrected statistics + provenance audit of the baseline table.

Fixes / checks (reviewer-driven, see docs/REVIEW_FIXES.md):
  P0-A  baseline table provenance: for each baseline row, compare per-day arrays with the same site's other feeder.  Rows whose raw actions do not depend on
        the grid (reference_raw_no_qp for safe_uncontrolled, collapsed policies) are IDENTICAL across feeders by construction; the audit says so explicitly
        and marks rows that violate constraints as NOT comparable in cost (their cost advantage is bought with violations).
  P0-B  non-learning seeds: listed per run (relative change < 1e-4 and train curve flat), kept in all headline numbers (intention-to-treat).
  P0-C  statistics: seed-level (n = seeds), day-level (n = test days, paired), cluster bootstrap; Wilcoxon with floating-point ties removed.

    PYTHONPATH=. python scripts/reanalyze_stats.py --dir <folder with e2e_*.json> --out <prefix>
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pifsrl.stats import summarise_pathwise, paired_day_stats

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
runs = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.dir, "e2e_*.json")))}
md, out = [], {"runs": {}, "baseline_provenance": [], "notes": []}

md.append("## A. Headline comparison (corrected statistics)\n")
md.append("seed-level = one relative change per policy (n = seeds); day-level = seed-averaged policy vs reference, paired over test days (n = days); "
          "cluster = bootstrap over seeds and days. Seeds share the test days, so the day-level p-value is not an independent-replication p-value. "
          "Floating-point residue (<1e-3 cost units) is a tie.\n")
md.append("| run | seeds (no-change) | ref | learned | seed-level mean [95% t-CI] | day-level paired CI95 (rel.) | days better/worse/tied | Wilcoxon p (ties removed) | cluster-bootstrap CI95 | learned-only mean |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for k, r in runs.items():
    pw = r.get("pathwise")
    if not pw: continue
    ref = np.array(r["reference"]["per_day"]); C = [v["qp"]["per_day"] for v in pw.values()]
    s = summarise_pathwise(C, ref); out["runs"][k] = s; sl, dl, cb = s["seed_level"], s["day_level_seed_avg"], s["cluster_bootstrap"]
    ci_t = sl.get("ci95_t", [float("nan")] * 2)
    md.append(f"| {k} | {sl['n_seeds']} ({sl['n_no_change']}) | {ref.mean():.1f} | {np.mean(C):.1f} | {100*sl['mean']:+.2f}% [{100*ci_t[0]:+.2f}, {100*ci_t[1]:+.2f}] | "
              f"[{100*dl['ci95'][0]/ref.mean():+.2f}, {100*dl['ci95'][1]/ref.mean():+.2f}]% | {dl['days_better']}/{dl['days_worse']}/{dl['days_tied']} | {dl['wilcoxon_p']:.3g} | "
              f"[{100*cb['ci95'][0]:+.2f}, {100*cb['ci95'][1]:+.2f}]% | {100*sl.get('learned_only_mean', float('nan')):+.2f}% |")
    if sl["n_no_change"]:
        dead = [n for n, v in pw.items() if abs(v["qp"]["vs_ref"]["rel"]) < 1e-4]
        out["notes"].append(f"{k}: non-learning seeds {dead}; train cost {[ (round(pw[n]['train_start'],2), round(pw[n]['train_end'],2)) for n in dead]} (flat = gradient never moved the policy)")

# ---- P0-A provenance of baseline rows
md.append("\n## B. Baseline provenance audit (are 69-bus rows copies of 33-bus rows?)\n")
md.append("| site | baseline | ieee33 cost | ieee69 cost | per-day arrays identical? | violating-step rate 33 / 69 | interpretation |\n|---|---|---|---|---|---|---|")
def rows_of(r):
    B = r.get("baselines") or {}; d = {}
    for nm, x in B.items():
        if nm in ("lagrangian_penalty", "td3_soft_penalty"):
            for mode in ("raw", "then_qp"):
                for s, y in x.items():
                    if mode in y: d[f"{nm.split('_')[0]}_{mode}_{s if str(s).startswith(('fixed','dual','seed')) else 'seed' + str(s)}"] = y[mode]
        else: d[nm] = x
    return d
for site in sorted({k.split("_")[1] for k in runs if k.startswith("ieee")}):
    k33, k69 = f"ieee33_{site}_random_residual", f"ieee69_{site}_random_residual"
    if k33 not in runs or k69 not in runs: continue
    r33, r69 = rows_of(runs[k33]), rows_of(runs[k69])
    for nm in r33:
        if nm not in r69: continue
        same = bool(np.allclose(r33[nm]["per_day"], r69[nm]["per_day"], atol=1e-6))
        v33, v69 = r33[nm]["viol_step_rate"], r69[nm]["viol_step_rate"]
        if same and ("raw" in nm or nm == "reference_raw_no_qp"):
            why = "same actions, grid-independent cost (no projection => the grid cannot change what is bought); only violations differ. NOT a copy-paste error."
        elif same:
            why = "IDENTICAL per-day costs on two different grids with a projection in the loop: SUSPICIOUS, check source JSON."
        else: why = "differs (grid-dependent)"
        out["baseline_provenance"].append({"site": site, "baseline": nm, "identical": same, "viol33": v33, "viol69": v69, "why": why})
        md.append(f"| {site} | {nm} | {r33[nm]['mean']:.1f} | {r69[nm]['mean']:.1f} | {same} | {v33:.4f} / {v69:.4f} | {why} |")
    for nm in ("lagrangian_raw", "lagrangian_then_qp"):
        c = [r["baselines"]["lagrangian_penalty"][s][nm.split("_", 1)[1]]["mean"] for r in (runs[k69],) for s in r["baselines"]["lagrangian_penalty"]]
        if len(set(np.round(c, 3))) == 1: out["notes"].append(f"{k69}: all {len(c)} Lagrangian seeds give the same {nm} cost {c[0]:.1f}: the penalty learner collapsed to one saturated policy (dual overshoot), so it is a degenerate baseline")

# ---- baselines table with feasibility masking
md.append("\n## C. Head-to-head table with feasibility masking\n")
md.append("A row that violates constraints (exact AC) is NOT cost-comparable with a feasible method: its cost advantage is bought by violating. Its 'vs ref' is shown in brackets and marked INFEASIBLE.\n")
md.append("| run | method | cost | vs ref | violating-step rate | served | comparable? |\n|---|---|---|---|---|---|---|")
for k, r in runs.items():
    if not r.get("baselines"): continue
    ref = r["reference"]["mean"]
    md.append(f"| {k} | reference (+QP) | {ref:.1f} | 0 | {r['reference'].get('viol_step_rate', float('nan')):.4f} | {r['reference']['served']:.3f} | yes |")
    for nm, y in rows_of(r).items():
        if "seed" in nm and not nm.endswith("seed0"): continue
        if "viol_step_rate" not in y: continue
        v = y["viol_step_rate"]; rel = (y["mean"] - ref) / ref * 100
        md.append(f"| {k} | {nm} | {y['mean']:.1f} | {'[' if v > 0 else ''}{rel:+.2f}%{']' if v > 0 else ''} | {v:.4f} | {y['served']:.3f} | {'yes' if v == 0 else 'NO - INFEASIBLE'} |")
    pw = r["pathwise"]; md.append(f"| {k} | OURS | {np.mean([x['qp']['mean'] for x in pw.values()]):.1f} | {100*(np.mean([x['qp']['mean'] for x in pw.values()])-ref)/ref:+.2f}% | {np.mean([x['qp']['viol_step_rate'] if 'viol_step_rate' in x['qp'] else 0 for x in pw.values()]):.4f} | {np.mean([x['qp']['served'] for x in pw.values()]):.3f} | yes |")

# ---- certificate metric table
md.append("\n## D. Certificate metrics (definitions in docs/SAFETY_METRICS.md)\n")
md.append("| run | alpha | policy | V: AC-violation step rate | F: tightened rows unsatisfied by the executed action (model view) | V and not F | bound | V<=bound? | (V and not F)<=bound? |\n|---|---|---|---|---|---|---|---|---|")
for k, r in runs.items():
    for al, d in (r.get("certificate") or {}).items():
        for pol, x in d.items():
            V, F, VnF, b = x["empirical_violation_step_rate"], x.get("infeasible_step_rate", float("nan")), x.get("violation_not_infeasible_rate", float("nan")), x["aci"]["bound_joint"]
            md.append(f"| {k} | {al} | {pol} | {V:.4f} | {F:.4f} | {VnF:.4f} | {b:.4f} | {V <= b} | {VnF <= b} |")
            if V > b: out["notes"].append(f"{k} alpha={al} {pol}: raw violation rate {V:.4f} EXCEEDS the bound {b:.4f}; the guarantee covers only (V and not F)={VnF:.4f} with F={F:.4f} (decomposition is nearly vacuous when F~1)")
open(a.out + "_reanalysis.md", "w").write("\n".join(md) + "\n\n## Notes\n" + "\n".join("- " + n for n in dict.fromkeys(out["notes"])) + "\n")
json.dump(out, open(a.out + "_reanalysis.json", "w"), indent=1, default=float)
print("\n".join(md)); print("\nNOTES"); [print("-", n) for n in dict.fromkeys(out["notes"])]
