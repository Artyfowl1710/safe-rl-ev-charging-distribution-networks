"""Generate every table/number of the rebuilt IEEE manuscript from the STORED full_cuda JSON (no re-run, no hand-typed values).
Usage: python scripts/make_ieee_v3_tables.py --dir docs/study_new/full_cuda --out docs/paper_ieee/generated
Outputs: tab_main.tex, tab_chrono.tex, tab_baselines.tex, tab_raw.tex, tab_h2h.tex, tab_ablation.tex, tab_cert.tex, tab_gor.tex, tab_transfer.tex, numbers.tex, summary.md
Head-to-head (ours vs Lagrangian+QP / TD3+QP) is computed here from the stored per-day arrays: seed-averaged per-day costs, paired over the shared test days,
percentile bootstrap over days (4000 resamples).  Baseline seed counts (3 Lagrangian, 2 TD3) are printed in the tables and are NOT matched to the 10 seeds of the proposed method."""
import argparse, json, os, math
import numpy as np
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="docs/study_new/full_cuda"); ap.add_argument("--out", default="docs/paper_ieee/generated"); ap.add_argument("--matched", default="", help="optional dir with e2e_<world>_random_matched.json (10-seed baselines from run_matched_baselines.sh); replaces the 3/2-seed baselines in the tables"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
PRICE_NOTE = " Prices: SCE time-of-use stand-in schedule (price source (a)), demand charge 1.5~\\$/kW-day, stress regime (2$\\times$ EV load, hub capacity at two thirds of the site rating)."   # REVIEW PACK: every table states its price source
J = lambda n: json.load(open(os.path.join(a.dir, n)))
RA = J("corrected_reanalysis_reanalysis.json")["runs"]
WORLDS = [("ieee33_jpl", "IEEE-33 / JPL"), ("ieee69_jpl", "IEEE-69 / JPL"), ("ieee33_caltech", "IEEE-33 / Caltech"), ("ieee69_caltech", "IEEE-69 / Caltech")]
pct = lambda x, d=2: f"{100*x:+.{d}f}\\%".replace("+-", "-")
ci = lambda c, d=2: f"[{100*c[0]:+.{d}f}, {100*c[1]:+.{d}f}]"
def pv(p): return "$<10^{-4}$" if p < 1e-4 else (f"{p:.4f}" if p >= 0.001 else f"{p:.1e}".replace("e-0", "\\!\\times\\!10^{-").replace("e-", "\\!\\times\\!10^{-") + "}$").replace("$", "") if False else (f"{p:.3f}" if p >= 0.001 else f"${p:.1e}$".replace("e-0", "\\times10^{-") + "}") if False else (f"{p:.3f}" if p >= 0.001 else "$" + f"{p:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}$")
def fit(t):
    return t.replace("\\begin{tabular}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}", 1).replace("\\end{tabular}", "\\end{tabular}}", 1)
def put(name, s): open(os.path.join(a.out, name), "w").write(s)
E = {}
for w, _ in WORLDS:
    for sp in ("random", "chrono2019"):
        f = f"e2e_{w}_{sp}_residual.json"
        if os.path.exists(os.path.join(a.dir, f)): E[(w, sp)] = J(f)
NUM = {}; md = ["# IEEE v3 tables: provenance = stored JSON in " + a.dir + "\n"]

# ---------------- main + chrono
def main_table(sp, name, cap, lab):
    L = ["\\begin{table*}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}\\caption{" + cap + PRICE_NOTE + "}\\label{" + lab + "}",
         "\\begin{tabular}{@{}lccccccc@{}}\\toprule Case & Ref. (\\$/day) & Learned & Change [95\\% $t$-CI over seeds] & Day-paired 95\\% CI & Days better/worse & Cluster-bootstrap 95\\% CI & Wilcoxon $p$ \\\\\\midrule"]
    for w, lab_ in WORLDS:
        k = f"{w}_{sp}_residual"
        if k not in RA or (w, sp) not in E: continue
        r = RA[k]; e = E[(w, sp)]; s, d, c = r["seed_level"], r["day_level_seed_avg"], r["cluster_bootstrap"]
        ref = e["reference"]["mean"]; ln = ref * (1 + s["mean"])
        # day_level ci95 is stored in $/day (cost units), NOT relative: divide by the reference mean (unit check below)
        dci = [x / ref for x in d["ci95"]]; assert abs(d["rel"] - d["diff_mean"] / ref) < 2e-3, (k, d["rel"], d["diff_mean"] / ref)
        L.append(f"{lab_} & {ref:.1f} & {ln:.1f} & {pct(s['mean'])} {ci(s['ci95_t'])} & {ci(dci)} & {d['days_better']}/{d['days_worse']} & {ci(c['ci95'])} & {pv(d['wilcoxon_p'])} \\\\")
        NUM[f"{w}_{sp}_chg"] = s["mean"]; NUM[f"{w}_{sp}_ref"] = ref; NUM[f"{w}_{sp}_learned"] = ln
        md.append(f"- {k}: ref {ref:.1f}, learned {ln:.1f}, {100*s['mean']:+.2f}% seed CI {ci(s['ci95_t'])}, day CI {ci(dci)}, {d['days_better']}/{d['days_worse']}, cluster {ci(c['ci95'])}, W p={d['wilcoxon_p']:.3g}, n_seeds={s['n_seeds']}")
    L.append("\\bottomrule\\end{tabular}\\end{table*}"); put(name, "\n".join(L) + "\n")
main_table("random", "tab_main.tex", "Held-out operating cost, random split (20 test days, 10 trained policy seeds). Negative change = learned policy cheaper than the violation-free reference. Seed-level intervals use one relative change per policy; day-paired and cluster-bootstrap intervals treat the 20 shared test days as the replicates (seeds share them, so the day-level $p$ is not an independent-replication $p$). Zero exact-AC violations in every run.", "tab:main")
main_table("chrono2019", "tab_chrono.tex", "Chronological split (train 1 Jan--2 Aug 2019, test 9 Aug--31 Dec 2019; 10 seeds). IEEE-33/Caltech is not significant at day level: the day-paired and cluster intervals include zero.", "tab:chrono")

# ---------------- baselines (cost with QP; raw feasibility)
def per_day_mean(lst): return np.mean(np.array(lst, float), axis=0)
def boot_pair(x, y, n=4000, seed=0):
    d = (np.asarray(x) - np.asarray(y)) / np.asarray(y); rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), (n, len(d)))
    m = np.asarray(x).mean() / np.asarray(y).mean() - 1
    bs = [(np.asarray(x)[i].mean() / np.asarray(y)[i].mean() - 1) for i in idx]
    return float(m), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
H2H = {}
rows_cost = {}; rows_raw = {}
for w, lab_ in WORLDS:
    e = E.get((w, "random"));
    if not e: continue
    ref = e["reference"]["mean"]; B = e["baselines"]
    mf = os.path.join(a.matched, f"e2e_{w}_random_matched.json") if a.matched else ""
    if mf and os.path.exists(mf):
        M_ = json.load(open(mf)); assert abs(M_["reference"]["mean"] - ref) / ref < 5e-3, (w, "matched run reference differs from main run"); B = M_["baselines"]
    lag = B["lagrangian_penalty"]
    def grp(prefix):
        ks = [k for k in lag if k.startswith(prefix + "_seed")]
        return ks
    rec = {}
    rec["Reference + QP"] = (ref, None, e["reference"]["viol_step_rate"], 1)
    rec["POCS-10 + QP"] = (B["pocs_k10_then_qp"]["mean"], None, B["pocs_k10_then_qp"]["viol_step_rate"], 1)
    for nm, pre in (("Lagrangian $\\lambda{=}0.3$ + QP", "fixed0.3"), ("Lagrangian $\\lambda{=}3$ + QP", "fixed3.0"), ("Lagrangian $\\lambda{=}30$ + QP", "fixed30.0"), ("Lagrangian dual + QP", "dual")):
        ks = grp(pre); v = [lag[k]["then_qp"]["mean"] for k in ks]; rec[nm] = (float(np.mean(v)), (min(v), max(v)), float(np.mean([lag[k]["then_qp"]["viol_step_rate"] for k in ks])), len(ks))
    td = B["td3_soft_penalty"]; v = [td[k]["then_qp"]["mean"] for k in td]; rec["TD3 + QP"] = (float(np.mean(v)), (min(v), max(v)), 0.0, len(v))
    pw = e["pathwise"]; v = [pw[k]["qp"]["mean"] for k in pw if k.startswith("seed")]; rec["Proposed (pathwise, Cimmino)"] = (float(np.mean(v)), (min(v), max(v)), float(np.mean([pw[k]["qp"]["viol_step_rate"] for k in pw if k.startswith("seed")])), len(v))
    rows_cost[w] = (ref, rec)
    # raw (no QP) rows
    raw = {"Reference, no QP": (B["reference_raw_no_qp"]["mean"], B["reference_raw_no_qp"]["viol_step_rate"]),
           "Lagrangian $\\lambda{=}0.3$, no QP": (float(np.mean([lag[k]["raw"]["mean"] for k in grp("fixed0.3")])), float(np.mean([lag[k]["raw"]["viol_step_rate"] for k in grp("fixed0.3")]))),
           "Lagrangian dual, no QP": (float(np.mean([lag[k]["raw"]["mean"] for k in grp("dual")])), float(np.mean([lag[k]["raw"]["viol_step_rate"] for k in grp("dual")]))),
           "TD3, no QP": (float(np.mean([td[k]["raw"]["mean"] for k in td])), float(np.mean([td[k]["raw"]["viol_step_rate"] for k in td])))}
    rows_raw[w] = raw
    # head to head, per-day, seed-averaged
    ours = per_day_mean([pw[k]["qp"]["per_day"] for k in pw if k.startswith("seed")])
    for nm, ks, getter in (("Lagrangian $\\lambda{=}0.3$ + QP", grp("fixed0.3"), lambda k: lag[k]["then_qp"]["per_day"]), ("Lagrangian dual + QP", grp("dual"), lambda k: lag[k]["then_qp"]["per_day"]), ("TD3 + QP", list(td), lambda k: td[k]["then_qp"]["per_day"])):
        other = per_day_mean([getter(k) for k in ks]); m, c = boot_pair(ours, other); d = ours - other
        tied = np.abs(d) < 1e-3; nz = d[~tied]
        p = float(wilcoxon(nz).pvalue) if len(nz) > 5 else float("nan")
        H2H[(w, nm)] = (m, c, int((d < -1e-3).sum()), int((d > 1e-3).sum()), p, len(ks))
L = ["\\begin{table*}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\\caption{Mean cost per day (\\$) on the 20 held-out days, all methods through the same exact QP safety layer and exact-AC evaluation (random split). Parenthesis: change against the reference. Brackets: min--max over trained seeds. Baseline seed counts differ from the proposed method's 10 seeds (Lagrangian: 3, TD3: 2) and are not matched; see Table~\\ref{tab:h2h}." + PRICE_NOTE + "}\\label{tab:baselines}",
     "\\begin{tabular}{@{}l" + "c" * len(rows_cost) + "@{}}\\toprule Method & " + " & ".join(l for w, l in WORLDS if w in rows_cost) + " \\\\\\midrule"]
names = list(next(iter(rows_cost.values()))[1].keys())
for nm in names:
    cells = []
    for w, _ in WORLDS:
        if w not in rows_cost: continue
        ref, rec = rows_cost[w]; c, rg, vr, n = rec[nm]; chg = c / ref - 1
        cells.append(f"{c:.1f} ({100*chg:+.1f}\\%)" + (f" [{rg[0]:.0f}--{rg[1]:.0f}]" if rg and n > 1 else ""))
    L.append(nm + (" ($n{=}10$)" if "Proposed" in nm else (f" ($n{{=}}{max(rows_cost[w][1][nm][3] for w in rows_cost)}$)" if ("Lagrangian" in nm or "TD3" in nm) else "")) + " & " + " & ".join(cells) + " \\\\")
L.append("\\bottomrule\\end{tabular}\\end{table*}"); put("tab_baselines.tex", "\n".join(L) + "\n")
L = ["\\begin{table}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\\caption{Without the QP safety layer the learned or tuned policies break the exact-AC limits: violating-step rate (cost in \\$/day). The cost advantage of an infeasible policy is bought by violating and is not comparable.}\\label{tab:raw}",
     "\\begin{tabular}{@{}l" + "c" * len(rows_raw) + "@{}}\\toprule Policy, no QP & " + " & ".join(l.replace("IEEE-", "") for w, l in WORLDS if w in rows_raw) + " \\\\\\midrule"]
for nm in next(iter(rows_raw.values())).keys():
    L.append(nm + " & " + " & ".join(f"{100*rows_raw[w][nm][1]:.1f}\\% ({rows_raw[w][nm][0]:.0f})" for w, _ in WORLDS if w in rows_raw) + " \\\\")
L.append("\\bottomrule\\end{tabular}\\end{table}"); put("tab_raw.tex", fit("\n".join(L) + "\n"))
L = ["\\begin{table}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.6pt}\\caption{Head-to-head, proposed (10-seed mean per day) versus baselines through the same QP, paired over the 20 test days: relative cost difference with a day-bootstrap 95\\% interval, days cheaper/dearer, Wilcoxon $p$ (ties removed). Negative = proposed cheaper. Lagrangian and TD3 use 3 and 2 seeds.}\\label{tab:h2h}",
     "\\begin{tabular}{@{}llcccc@{}}\\toprule Case & vs. & Diff. & 95\\% CI & Better/worse & $p$ \\\\\\midrule"]
for (w, nm), (m, c, b, wr, p, n) in H2H.items():
    lab_ = dict(WORLDS)[w]; L.append(f"{lab_} & {nm.replace(' + QP','')} & {pct(m)} & {ci(c)} & {b}/{wr} & {pv(p) if p==p else '--'} \\\\")
    NUM[f"h2h_{w}_{nm[:12]}"] = m; md.append(f"- h2h {w} vs {nm}: {100*m:+.2f}% CI {ci(c)} better/worse {b}/{wr} p={p:.3g} (baseline seeds={n})")
L.append("\\bottomrule\\end{tabular}\\end{table}"); put("tab_h2h.tex", fit("\n".join(L) + "\n"))

# ---------------- ablations
AB = [("Default (residual margin, $\\beta{=}1$)", "random_residual"), ("$\\beta{=}0.5$", "random_residual_beta0.5"), ("Ray-scaling restoration", "random_residual_ray"), ("v1 protocol (legacy init, inclusive clamp)", "random_residual_v1repro"), ("Margin from $F_{\\rm base}$ only", "random_fbase"), ("No world-model margin", "random_none")]
L = ["\\begin{table*}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\\caption{Ablations, 10 seeds each. Change against the reference with seed-level 95\\% $t$-CI; ``dead'' counts seeds whose policy never moved from the reference (zero training signal). Rows marked $^\\dagger$ have missing entries where the run was not made.}\\label{tab:abl}",
     "\\begin{tabular}{@{}lcccc@{}}\\toprule Variant & IEEE-33/JPL & dead & IEEE-69/JPL & dead \\\\\\midrule"]
for nm, suf in AB:
    cells = []
    for w in ("ieee33_jpl", "ieee69_jpl"):
        k = f"{w}_{suf}"
        if k in RA:
            s = RA[k]["seed_level"]; cells += [f"{pct(s['mean'])} {ci(s['ci95_t'])}", str(s["n_no_change"])]; NUM[f"abl_{w}_{suf}"] = s["mean"]
        else: cells += ["--", "--"]
    L.append(nm + (" $^\\dagger$" if "--" in cells and "dagger" not in nm else "") + " & " + " & ".join(cells) + " \\\\")      # REVIEW PACK: mark rows with missing runs (caption promised a dagger, no row carried it)
L.append("\\bottomrule\\end{tabular}\\end{table*}"); put("tab_ablation.tex", "\n".join(L) + "\n")

# ---------------- certificate (alpha 0.05) nominal + shifts
L = ["\\begin{table}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.8pt}\\caption{Safety audit at $\\alpha=0.05$ (joint bound 6.07\\%), pooled over all audited trained policies (number of policies and evaluated steps in the last columns). $V$: exact-AC violating-step rate; $F$: executed action breaks the tightened rows according to the model; $V\\wedge\\neg F$: the event that Proposition~4 bounds; CE: audit counterexamples. At the strongest shift $F\\approx1$ and the decomposition is nearly vacuous: $V$ alone exceeds the bound.}\\label{tab:cert}",
     "\\begin{tabular}{@{}llcccccc@{}}\\toprule Feeder & Condition & $V$ & $F$ & $V\\wedge\\neg F$ & CE & Policies & Steps \\\\\\midrule"]
def au(e, al="0.05"):
    """REVIEW PACK: pool the audit over EVERY audited trained policy (weights = evaluated steps) instead of reporting seed 0 only."""
    runs = [v["audit"] for k, v in e["certificate"][al].items() if k.startswith("seed")]
    n = np.array([r["n_steps"] for r in runs], float); w = n / n.sum()
    out = {k: float(sum(wi * r[k] for wi, r in zip(w, runs))) for k in ("V_rate", "F_rate", "V_and_not_F_rate")}
    out.update({"counterexamples": int(sum(r["counterexamples"] for r in runs)), "n_policies": len(runs), "n_steps": int(n.sum())}); return out
for w, tag in (("ieee33_jpl", "ieee33"), ("ieee69_jpl", "ieee69")):
    for nm, fn in (("nominal", f"e2e_{w}_random_residual.json"), ("$Z\\times1.3$", f"e2e_{w}_shift1.3_1.0.json"), ("$Z\\times1.45$", f"e2e_{w}_shift1.45_1.0.json"), ("$Z\\times1.6$, load $\\times1.1$", f"e2e_{w}_shift1.6_1.1.json")):
        if not os.path.exists(os.path.join(a.dir, fn)): continue
        e = J(fn); d = au(e); L.append(f"{tag.replace('ieee','IEEE-')} & {nm} & {100*d['V_rate']:.2f}\\% & {100*d['F_rate']:.2f}\\% & {100*d['V_and_not_F_rate']:.2f}\\% & {d['counterexamples']} & {d['n_policies']} & {d['n_steps']} \\\\")
        md.append(f"- cert {w} {nm}: V={100*d['V_rate']:.2f}% F={100*d['F_rate']:.2f}% V&~F={100*d['V_and_not_F_rate']:.2f}% CE={d['counterexamples']}")
L.append("\\bottomrule\\end{tabular}\\end{table}"); put("tab_cert.tex", "\n".join(L) + "\n")

# ---------------- GOR
G = J("gor.json"); L = ["\\begin{table}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\\caption{Restoration-operator sensitivity over 72 sampled slots per feeder. GOR: gradient-observability along the radial (action-scale) direction. The Cimmino median radial GOR is also near zero: the mean is driven by a minority of slots, so this is a local sensitivity statement, not a claim that every direction stays observable.}\\label{tab:gor}",
     "\\begin{tabular}{@{}llcccc@{}}\\toprule Feeder & Operator & GOR mean & GOR median & Jacobian gain & $\\sigma_{\\min}$ mean \\\\\\midrule"]
for f in ("ieee33", "ieee69"):
    for op, on in (("ray_scaling", "ray scaling"), ("cimmino_pgd10", "Cimmino/PGD-10")):
        s = G[f]["summary"][op]; L.append(f"{f.replace('ieee','IEEE-')} & {on} & ${s['gor_radial']['mean']:.2e}$ & ${s['gor_radial']['median']:.2e}$ & {s['mean_gain']['mean']:.3f} & ${s['sigma_min']['mean']:.1e}$ \\\\")
L.append("\\bottomrule\\end{tabular}\\end{table}"); put("tab_gor.tex", fit("\n".join(L) + "\n"))

# ---------------- transfer
L = ["\\begin{table}[!t]\\centering\\footnotesize\\caption{Cross-feeder transfer: policy trained on IEEE-33/JPL, evaluated on IEEE-69/JPL with the target feeder's margins recalibrated. This is not zero-shot deployment.}\\label{tab:transfer}\\begin{tabular}{@{}lcc@{}}\\toprule Policy & Change vs. reference & 95\\% CI (seeds) \\\\\\midrule"]
for nm, k in (("Trained on IEEE-69", "ieee69_jpl_random_residual"), ("Transferred from IEEE-33", "transfer33to69_jpl"), ("Transferred, source margins", "transfer33to69_jpl_sourcemargins")):
    if k in RA: s = RA[k]["seed_level"]; L.append(f"{nm} & {pct(s['mean'])} & {ci(s['ci95_t'])} \\\\")
L.append("\\bottomrule\\end{tabular}\\end{table}"); put("tab_transfer.tex", "\n".join(L) + "\n")

# numbers
tex = []
for k, v in NUM.items(): tex.append(f"\\newcommand{{\\num{k.replace('_','').replace('.','').replace('3','three').replace('6','six').replace('9','nine').replace('1','one').replace('4','four').replace('5','five').replace('0','zero').replace('2','two').replace('7','seven').replace('8','eight')}}}{{{100*v:+.2f}\\%}}")
put("numbers.tex", "\n".join(tex) + "\n"); put("summary.md", "\n".join(md) + "\n"); print("\n".join(md))
