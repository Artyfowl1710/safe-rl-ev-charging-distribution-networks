"""Evaluation-free analysis of stored IEEE e2e records: served-energy change, share of oracle headroom, and per-day gain vs per-day reference cost / headroom.  Reads docs/study_new/full_cuda_v7/e2e_<world>_<split>_residual.json only."""
import json, glob, os, numpy as np
from scipy.stats import spearmanr
D = "docs/study_new/full_cuda_v7"; rows = []
for split in ("random", "chrono2019"):
    for w in ("ieee33_jpl", "ieee69_jpl", "ieee33_caltech", "ieee69_caltech"):
        f = f"{D}/e2e_{w}_{split}_residual.json"
        if not os.path.exists(f): continue
        d = json.load(open(f)); ref = np.array(d["reference"]["per_day"], float); orc = np.array(d["oracle_lp_corrected"]["per_day"], float) if "oracle_lp_corrected" in d else None
        seeds = [d["pathwise"][k]["qp"] for k in d["pathwise"] if k.startswith("seed") and "qp" in d["pathwise"][k]]
        lrn = np.mean([np.array(q["per_day"], float) for q in seeds], axis=0)
        gain = (ref - lrn); head = (ref - orc) if orc is not None else np.full_like(ref, np.nan)
        rho = spearmanr(gain, ref)[0]; rho_h = spearmanr(gain, head)[0] if orc is not None else float('nan')
        rows.append(dict(world=w, split=split, ref=float(ref.mean()), learned=float(lrn.mean()), oracle=(float(orc.mean()) if orc is not None else None), gain_pct=100 * gain.mean() / ref.mean(),
                         headroom_pct=(100 * head.mean() / ref.mean()) if orc is not None else None, share_of_headroom_pct=(100 * gain.mean() / head.mean()) if (orc is not None and head.mean() > 1e-9) else None,
                         served_ref=d["reference"]["served"], served_learned=float(np.mean([q["served"] for q in seeds])), n_seeds=len(seeds),
                         rho_gain_vs_refcost=float(rho), rho_gain_vs_headroom=float(rho_h), oracle_is_bound=(bool(head.mean() > 0) if orc is not None else None)))
os.makedirs("results/ieee_extra", exist_ok=True); json.dump(rows, open("results/ieee_extra/gain_analysis.json", "w"), indent=1)
for r in rows: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

# ---- LaTeX table (written next to the IEEE salvage draft)
names = {"ieee33_jpl": "IEEE-33/JPL", "ieee69_jpl": "IEEE-69/JPL", "ieee33_caltech": "IEEE-33/Caltech", "ieee69_caltech": "IEEE-69/Caltech"}
L = [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{4pt}\caption{What the stored records say about the gain (ten-seed mean policy, 20 held-out days). Served is delivered over requested energy for the violation-free reference and the learned policy; $\rho$ is the Spearman correlation across the 20 days between the day's saving and the reference's cost on that day. Computed from the stored result files only.}\label{tab:gainwhere}",
     r"\begin{tabular}{@{}llccc@{}}\toprule Case & Split & Gain (\%) & Served ref.\ $\to$ learned (\%) & $\rho$ (saving vs.\ ref.\ cost)\\\midrule"]
for r in rows:
    L.append(f"{names[r['world']]} & {'random' if r['split']=='random' else 'chrono.'} & {r['gain_pct']:.1f} & {100*r['served_ref']:.1f} $\\to$ {100*r['served_learned']:.1f} & {r['rho_gain_vs_refcost']:.2f}\\\\")
L.append(r"\bottomrule\end{tabular}\end{table}")
open("results/ieee_extra/tab_gainwhere.tex", "w").write("\n".join(L))
