"""Extra detector metrics (accuracy, balanced accuracy, precision, recall, F1, MCC, realised FPR, Wilson intervals) derived ONLY from the stored E5 results.
No retraining or re-simulation: E5 stores, per (attack, detector, target-FPR), the number of attacked/benign steps, the realised FPR on benign test days, the TPR on
attacked steps, the threshold, time-to-detect and the 3-of-8 day-alarm rate.  Confusion counts are reconstructed as TP=round(tpr*n_pos), FP=round(fpr*n_neg).
CAVEATS (also written into the outputs): steps within a day are autocorrelated, so step-level Wilson intervals UNDERSTATE uncertainty - read them as lower bounds;
E5 uses n_pos == n_neg (balanced), so accuracy == balanced accuracy and precision is for 50 % prevalence (real prevalence is far lower -> real precision lower).
Usage: python scripts/detector_extra_metrics.py --dir results/acm_full --out docs/paper_acm/generated"""
import argparse, json, math, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/acm_full"); ap.add_argument("--out", default="docs/paper_acm/generated")
ap.add_argument("--fpr", default="0.01"); ap.add_argument("--primary", default="ieee33_jpl"); ap.add_argument("--prevalence", type=float, default=0.05, help="assumed fraction of attacked steps for prevalence-adjusted precision"); a = ap.parse_args()
DETS = ["rule", "iforest", "lstm", "or_phantom", "residual", "or_all"]
esc = lambda s: s.replace("_", "\\_").replace("{+}", "{+}")


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def metrics(r, f):
    d = r["at_fpr"][f]; P, N = r["n_pos_steps"], r["n_neg_steps"]
    TP = round(d["tpr"] * P); FP = round(d["fpr_realised"] * N); FN = P - TP; TN = N - FP
    tpr = TP / P; fpr = FP / N; tnr = 1 - fpr
    prec = TP / (TP + FP) if TP + FP else float("nan"); rec = tpr
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and prec + rec > 0 else float("nan")
    den = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)); mcc = (TP * TN - FP * FN) / den if den > 0 else 0.0
    pi = a.prevalence; ppv = pi * tpr / (pi * tpr + (1 - pi) * fpr) if (pi * tpr + (1 - pi) * fpr) > 0 else float("nan")
    return dict(ppv_prev=ppv, auc=r["auc"], tpr=tpr, fpr=fpr, acc=(TP + TN) / (P + N), bacc=(tpr + tnr) / 2, prec=prec, f1=f1, mcc=mcc, ttd=d["time_to_detect"], day=d["alarm_day_3of8"],
                tpr_ci=wilson(TP, P), fpr_ci=wilson(FP, N), P=P, N=N, thr=d["threshold"])


worlds = [w for w in sorted(os.listdir(a.dir)) if os.path.exists(os.path.join(a.dir, w, "E5.json"))]
os.makedirs(os.path.join(a.out, "tables"), exist_ok=True); md = ["# Extra detector metrics (derived from stored E5; no re-run)\n",
    f"Target step-FPR {float(a.fpr):.1%}. Thresholds were set on benign calibration days; FPR below is the REALISED rate on benign test days.\n",
    "**Caveats.** Step-level Wilson 95% intervals ignore within-day autocorrelation and understate uncertainty (lower bounds). E5 is class-balanced (n_pos = n_neg), so accuracy = balanced accuracy and precision/F1 refer to 50% prevalence; with realistic low attack prevalence precision/F1 would be lower. Averages are unweighted means over the listed attacks.\n"]
csv = ["world,attack,detector,target_fpr,tpr,fpr_realised,accuracy,balanced_acc,precision,f1,mcc,auc,ttd,alarm_day_3of8,tpr_lo,tpr_hi,fpr_lo,fpr_hi,n_pos,n_neg,threshold"]
summ = {}
for w in worlds:
    rows = json.load(open(os.path.join(a.dir, w, "E5.json")))["rows"]; by = {(r["attack"], r["detector"]): r for r in rows}; atks = list(dict.fromkeys(r["attack"] for r in rows))
    M = {(at, d): metrics(by[(at, d)], a.fpr) for at in atks for d in DETS if (at, d) in by}
    for (at, d), m in M.items():
        csv.append(",".join(map(str, [w, at, d, a.fpr, m["tpr"], m["fpr"], m["acc"], m["bacc"], m["prec"], m["f1"], m["mcc"], m["auc"], m["ttd"], m["day"], *m["tpr_ci"], *m["fpr_ci"], m["P"], m["N"], m["thr"]])))
    # macro summary per detector
    S = {d: {k: float(np.nanmean([M[(at, d)][k] for at in atks if (at, d) in M])) for k in ["auc", "tpr", "fpr", "acc", "prec", "f1", "mcc", "day", "ppv_prev"]} for d in DETS}
    summ[w] = S
    md.append(f"\n## {w}: macro-average over {len(atks)} attacks\n\n| detector | AUC | TPR | realised FPR | accuracy | precision (50% prev.) | precision (" + f"{a.prevalence:.0%}" + " prev.) | F1 | MCC | day-alarm (3 of 8) |\n|---|---|---|---|---|---|---|---|---|---|")
    for d in DETS:
        s = S[d]; md.append(f"| {d} | {s['auc']:.2f} | {s['tpr']:.1%} | {s['fpr']:.2%} | {s['acc']:.1%} | {s['prec']:.1%} | {s['ppv_prev']:.1%} | {s['f1']:.2f} | {s['mcc']:.2f} | {s['day']:.0%} |")
    md.append(f"\n### {w}: per attack (TPR / realised FPR / F1 / MCC)\n\n| attack | " + " | ".join(DETS) + " |\n|---|" + "---|" * len(DETS))
    for at in atks:
        md.append(f"| {at} | " + " | ".join(f"{M[(at,d)]['tpr']:.0%} / {M[(at,d)]['fpr']:.1%} / {M[(at,d)]['f1']:.2f} / {M[(at,d)]['mcc']:.2f}" if (at, d) in M else "-" for d in DETS) + " |")
    # LaTeX macro table
    L = ["\\begin{table}[t]\\centering\\scriptsize\\caption{" + esc(w) + f": detector accuracy metrics at a calibrated {float(a.fpr)*100:g}\\% step-level FPR, macro-averaged over the attack set (thresholds from held-out benign days; FPR is the realised rate on benign test days; E5 is class-balanced, so accuracy equals balanced accuracy and precision/F1 refer to 50\\% prevalence).}}\\label{{tab:detector_metrics_{w}}}",
         "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lcccccccc}\\toprule Detector & AUC & TPR & FPR & Acc. & Prec. (50\\%) & Prec. (" + f"{a.prevalence*100:g}" + "\\%) & F1 & MCC \\\\\\midrule"]
    for d in DETS:
        s = S[d]; L.append(f"{esc(d)} & {s['auc']:.2f} & {s['tpr']*100:.1f}\\% & {s['fpr']*100:.2f}\\% & {s['acc']*100:.1f}\\% & {s['prec']*100:.1f}\\% & {s['ppv_prev']*100:.1f}\\% & {s['f1']:.2f} & {s['mcc']:.2f} \\\\")
    L.append("\\bottomrule\\end{tabular}}\\end{table}"); open(os.path.join(a.out, "tables", f"detector_metrics_{w}.tex"), "w").write("\n".join(L) + "\n")

# ---- day-level uncertainty from E15 (per-test-day TPR / FPR); days, not steps, are the replicates
rng = np.random.default_rng(0)
for w in worlds:
    f15 = os.path.join(a.dir, w, "E15.json")
    if not os.path.exists(f15): continue
    rows15 = [r for r in json.load(open(f15))["rows"] if abs(r["target_fpr"] - float(a.fpr)) < 1e-12]
    atks15 = list(dict.fromkeys(r["attack"] for r in rows15)); md.append(f"\n## {w}: day-bootstrap 95% intervals (E15; macro over attacks, resampling test days)\n\n| detector | TPR [95% CI] | FPR [95% CI] |\n|---|---|---|")
    for d in DETS:
        T = np.array([[x for x in r["per_day_tpr"]] for r in rows15 if r["detector"] == d], float); Fp = np.array([r["per_day_fpr"] for r in rows15 if r["detector"] == d], float)
        if T.size == 0: continue
        def bs(X):
            m = np.nanmean(X, axis=0); n = len(m); idx = rng.integers(0, n, (2000, n)); v = np.nanmean(m[idx], axis=1); return float(np.nanmean(m)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        t, f_ = bs(T), bs(Fp); md.append(f"| {d} | {t[0]:.1%} [{t[1]:.1%}, {t[2]:.1%}] | {f_[0]:.2%} [{f_[1]:.2%}, {f_[2]:.2%}] |")
open(os.path.join(a.out, "detector_metrics.md"), "w").write("\n".join(md) + "\n"); open(os.path.join(a.out, "detector_metrics.csv"), "w").write("\n".join(csv) + "\n")
print("\n".join(md[:3])); [print(l) for l in md if l.startswith("| ") and ("residual" in l or "or_phantom" in l or "or_all" in l) and "%" in l and "/" not in l]
