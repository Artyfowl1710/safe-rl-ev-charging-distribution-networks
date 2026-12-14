"""REVIEW PACK: tables from the JSON written by scripts/run_review_pack.sh (no hand-typed numbers).

    python scripts/make_review_tables.py --dir docs/study_new/review_pack --out docs/study_new/review_pack/tables
Writes tables.md (readable) and tab_mpc.tex / tab_depnoise.tex / tab_gor_full.tex (IEEEtran-ready).
Inputs (all optional; missing files are skipped):  mpc_<feeder>_<site>_<split>.json, depnoise_<feeder>_<site>_s<sigma>.json, gor_full.json, voltage_sign.json
"""
import argparse, glob, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="docs/study_new/review_pack"); ap.add_argument("--out", default="docs/study_new/review_pack/tables"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NM = {"ieee33_jpl": "IEEE-33 / JPL", "ieee69_jpl": "IEEE-69 / JPL", "ieee33_caltech": "IEEE-33 / Caltech", "ieee69_caltech": "IEEE-69 / Caltech"}
pc = lambda x, d=1: f"{100 * x:+.{d}f}%"
MD, TEX = ["# Review-pack tables (generated)\n"], {}


def prop_mean(R):
    v = [s["qp"] for s in R.get("pathwise", {}).values()]
    return (float(np.mean([x["mean"] for x in v])), float(np.mean([x["viol"] for x in v]))) if v else (float("nan"), float("nan"))


# ---------------------------------------------------------------- A: MPC family
rows_md, rows_tex = [], []
for f in sorted(glob.glob(os.path.join(a.dir, "mpc_*_random.json"))):
    R = json.load(open(f)); w = os.path.basename(f)[4:-12]; ref = R["reference"]["mean"]; pm, pv = prop_mean(R)
    rows_md += [f"\n### {NM.get(w, w)}  (reference: {R['ref_kind']}, ${ref:.1f}/day)\n", "| Method (all through the same exact QP) | $/day | vs reference | proposed vs this [95% day-bootstrap] | AC-viol. steps (with QP) | raw MPC viol. steps (no QP) |", "|---|---|---|---|---|---|"]
    entries = [("Reference", ref, 0.0, None, R["reference"].get("viol_step_rate", 0.0), None)]
    for k, v in R.get("heuristics", {}).items():
        entries.append((k.replace("safe_", "") + " + QP", v["mean"], v["vs_ref"]["rel"], v.get("proposed_vs_this"), v["viol_step_rate"], None))
    for k, v in R.get("mpc", {}).items():
        nm = {"myopic": "MPC myopic (1 step)", "full": "MPC receding, full day"}.get(k, f"MPC {k[1:]}-step window") + " + QP"
        entries.append((nm, v["mean"], v["vs_ref"]["rel"], v.get("proposed_vs_this"), v["viol_step_rate"], (v.get("raw_no_qp") or {}).get("viol_step_rate")))
    entries.append(("**Proposed (pathwise), 10-seed mean**", pm, (pm - ref) / ref, None, pv, None))
    for nm, c, rel, pt, vs, raw in entries:
        ci = f"{pc(pt['rel'], 2)} [{100 * pt['ci95'][0] / c:+.1f}, {100 * pt['ci95'][1] / c:+.1f}]" if pt and "ci95" in pt else "--"
        rows_md.append(f"| {nm} | {c:.1f} | {pc(rel, 2)} | {ci} | {100 * vs:.2f}% | {'--' if raw is None else f'{100 * raw:.2f}%'} |")
        rows_tex.append(f"{NM.get(w, w)} & {nm.replace('**', '')} & {c:.1f} & {pc(rel, 2).replace('%', chr(92) + '%')} & {'--' if raw is None else f'{100 * raw:.1f}' + chr(92) + '%'} \\\\")
    mp = R.get("mpc", {})
    if mp:
        rows_md.append(f"\nMPC solver: " + "; ".join(f"{k}: {v['lp_solves']} LPs, {v['lp_failures']} failures, {v['lp_seconds']} s" for k, v in mp.items()))
MD += ["## A. MPC / heuristic baselines vs the proposed policy\n"] + (rows_md or ["(no mpc_*_random.json found)"])
TEX["tab_mpc.tex"] = "\\begin{table*}[!t]\\centering\\footnotesize\\caption{Receding-horizon (MPC) and heuristic baselines through the same QP and exact-AC evaluation (20 held-out days, random split). MPC knows connected sessions, day-ahead prices and feeder load but no future arrivals.}\\label{tab:mpc}\\begin{tabular}{@{}llccc@{}}\\toprule Case & Method & \\$/day & Change vs. ref. & Raw viol.\\ steps \\\\\\midrule\n" + "\n".join(rows_tex) + "\n\\bottomrule\\end{tabular}\\end{table*}\n"

# ---------------------------------------------------------------- B: departure-time uncertainty
D = {}
for f in glob.glob(os.path.join(a.dir, "depnoise_*_s*.json")):
    b = os.path.basename(f)[9:-5]; w, s = b.rsplit("_s", 1); D.setdefault(w, {})[float(s)] = json.load(open(f))
md_b, tex_b = ["| Case | dep. error std | reference $/day | proposed $/day (vs ref) | proposed unmet-energy-driven change | best MPC $/day (vs ref) | AC-viol. steps proposed / ref / MPC |", "|---|---|---|---|---|---|---|"], []
for w, d in sorted(D.items()):
    for s, R in sorted(d.items()):
        ref = R["reference"]["mean"]; pm, pv = prop_mean(R)
        mp = R.get("mpc", {}); best = min(mp.items(), key=lambda kv: kv[1]["mean"]) if mp else None
        served_p = float(np.mean([x["qp"]["served"] for x in R["pathwise"].values()])) if R.get("pathwise") else float("nan")
        md_b.append(f"| {NM.get(w, w)} | {s * 15:.0f} min | {ref:.1f} (served {R['reference']['served']:.3f}) | {pm:.1f} ({pc((pm - ref) / ref, 2)}; served {served_p:.3f}) | -- | "
                    + (f"{best[0]} {best[1]['mean']:.1f} ({pc(best[1]['vs_ref']['rel'], 2)})" if best else "--") + f" | {100 * pv:.2f}% / {100 * R['reference'].get('viol_step_rate', 0):.2f}% / " + (f"{100 * best[1]['viol_step_rate']:.2f}%" if best else "--") + " |")
        tex_b.append(f"{NM.get(w, w)} & {s * 15:.0f} & {ref:.1f} & {pm:.1f} & {pc((pm - ref) / ref, 2).replace('%', chr(92) + '%')} \\\\")
MD += ["\n## B. Departure-time uncertainty (controllers believe a dwell time perturbed by N(0, sigma); vehicles still leave on time)\n"] + (md_b if len(md_b) > 2 else ["(no depnoise_*.json found)"])
TEX["tab_depnoise.tex"] = "\\begin{table}[!t]\\centering\\footnotesize\\caption{Departure-time uncertainty: controllers act on a perturbed estimate of the remaining dwell time; the policy was trained with true departures.}\\label{tab:depnoise}\\begin{tabular}{@{}lcccc@{}}\\toprule Case & Std (min) & Ref. \\$/day & Proposed \\$/day & Change \\\\\\midrule\n" + "\n".join(tex_b) + "\n\\bottomrule\\end{tabular}\\end{table}\n"

# ---------------------------------------------------------------- C: full-pipeline Jacobian
g = os.path.join(a.dir, "gor_full.json")
if os.path.exists(g):
    G = json.load(open(g)); md_c = ["| Feeder | proposal | pipeline | GOR_radial mean | GOR_radial median | sigma_min mean | final ray scaling active |", "|---|---|---|---|---|---|---|"]; tex_c = []
    for e in G:
        for mode, r in e["results"].items():
            for k, s in r["summary"].items():
                act = f"{100 * r['cert_active_share']:.1f}%" if k == "cimmino10_full" else ("100%" if k == "ray" else "--")
                md_c.append(f"| {e['feeder']} | {mode} (n={r['n_violating']}) | {k} | {s['gor_radial']['mean']:.2e} | {s['gor_radial']['median']:.2e} | {s['sigma_min']['mean']:.1e} | {act} |")
                tex_c.append(f"{e['feeder'].replace('ieee', 'IEEE-')} & {mode.split('_')[0]} & {k.replace('_', ' ')} & ${s['gor_radial']['mean']:.2e}$ & ${s['gor_radial']['median']:.2e}$ & {act.replace('%', chr(92) + '%')} \\\\")
    MD += ["\n## C. Jacobian of the FULL deployed restoration pipeline\n"] + md_c
    TEX["tab_gor_full.tex"] = "\\begin{table}[!t]\\centering\\footnotesize\\caption{Radial gradient observability of the deployed restoration pipeline (violating slots only).}\\label{tab:gorfull}\\begin{tabular}{@{}lllccc@{}}\\toprule Feeder & Proposal & Pipeline & GOR mean & GOR median & Cert.\\ active \\\\\\midrule\n" + "\n".join(tex_c) + "\n\\bottomrule\\end{tabular}\\end{table}\n"
v = os.path.join(a.dir, "voltage_sign.json")
if os.path.exists(v):
    MD += ["\n## D. Sign of the LinDistFlow voltage error\n", "| Feeder | proposals | steps | min(v_LDF - v_AC) | max(v_LDF - v_AC) | steps with LDF below AC | max v_AC | one-sided = two-sided |", "|---|---|---|---|---|---|---|---|"]
    for e in json.load(open(v)):
        for k, r in e["results"].items():
            MD.append(f"| {e['feeder']} | {k} | {r['steps']} | {r['min(v_LDF - v_AC)']:+.2e} | {r['max(v_LDF - v_AC)']:+.2e} | {r['steps_with_any_negative_error_below_-1e-7']} | {r['max_v_AC']:.4f} | {r['one_sided_equals_two_sided']} |")

# ---------------------------------------------------------------- E: pooled safety audit (every audited policy, steps stated)
E = sorted(glob.glob(os.path.join(a.dir, "shift", "e2e_*.json")))
if E:
    MD += ["\n## E. Safety audit pooled over all audited policies (alpha = 0.05)\n", "| run | policies | steps | V (exact-AC viol.) | F (model-side flag) | V and not F | counterexamples |", "|---|---|---|---|---|---|---|"]
    for f in E:
        R = json.load(open(f)); runs = [v["audit"] for k, v in R.get("certificate", {}).get("0.05", {}).items() if k.startswith("seed")]
        if not runs: continue
        n = np.array([r["n_steps"] for r in runs], float); w_ = n / n.sum(); g = lambda k: float(sum(wi * r[k] for wi, r in zip(w_, runs)))
        MD.append(f"| {os.path.basename(f)[4:-5]} | {len(runs)} | {int(n.sum())} | {100 * g('V_rate'):.2f}% | {100 * g('F_rate'):.2f}% | {100 * g('V_and_not_F_rate'):.2f}% | {sum(r['counterexamples'] for r in runs)} |")

# ---------------------------------------------------------------- F: does the final ray-scaling certificate matter?  (ablation vs the stored full_cuda runs)
Fl = sorted(glob.glob(os.path.join(a.dir, "abl_nocert_*.json")))
if Fl:
    MD += ["\n## F. Restoration ablation incl. 'no final ray certificate' (10 seeds, random split, JPL)\n", "| Feeder | default (Cimmino + cert) | ray scaling | Cimmino WITHOUT final ray cert | dead seeds (no cert) |", "|---|---|---|---|---|"]
    for f in Fl:
        w = os.path.basename(f)[11:-5]; R = json.load(open(f)); sl = R.get("pathwise_summary", {}).get("seed_level", {})
        old = {}
        for nm, fn in (("def", f"e2e_{w}_random_residual.json"), ("ray", f"e2e_{w}_random_residual_ray.json")):
            p_ = os.path.join("docs/study_new/full_cuda", fn)
            if os.path.exists(p_):
                S_ = json.load(open(p_)).get("pathwise_summary", {}).get("seed_level", {}); old[nm] = pc(S_.get("mean", float("nan")), 2)
        MD.append(f"| {w} | {old.get('def', '--')} | {old.get('ray', '--')} | {pc(sl.get('mean', float('nan')), 2)} | {sl.get('n_no_change', '--')}/{sl.get('n_seeds', '--')} |")
open(os.path.join(a.out, "tables.md"), "w").write("\n".join(MD) + "\n")
for k, s in TEX.items(): open(os.path.join(a.out, k), "w").write(s)
print("\n".join(MD)); print("\nwritten to", a.out)
