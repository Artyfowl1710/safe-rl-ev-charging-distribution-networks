"""Forest plots for the IEEE manuscript, from the stored JSON only. Usage: python scripts/make_ieee_v3_figs.py --dir docs/study_new/full_cuda --out docs/paper_ieee/figs"""
import argparse, json, os, re
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="docs/study_new/full_cuda"); ap.add_argument("--out", default="docs/paper_ieee/figs"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
RA = json.load(open(os.path.join(a.dir, "corrected_reanalysis_reanalysis.json")))["runs"]
W = [("ieee33_jpl", "33/JPL"), ("ieee69_jpl", "69/JPL"), ("ieee33_caltech", "33/Caltech"), ("ieee69_caltech", "69/Caltech")]
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1, 1.15]})
y = 0; yt = []; yl = []
for sp, off, col, mk in (("random", 0.0, "#1b6ca8", "o"), ("chrono2019", 0.28, "#c4661f", "s")):
    for i, (w, lab) in enumerate(W):
        k = f"{w}_{sp}_residual"; r = RA[k]; m = 100 * r["seed_level"]["mean"]; c = [100 * x for x in r["cluster_bootstrap"]["ci95"]]
        ax[0].errorbar(m, i + off, xerr=[[m - c[0]], [c[1] - m]], fmt=mk, color=col, ms=3.5, capsize=2, lw=0.9, label=("random split" if sp == "random" else "chronological 2019") if i == 0 else None)
ax[0].axvline(0, color="k", lw=0.6); ax[0].set_yticks([i + 0.14 for i in range(4)]); ax[0].set_yticklabels([l for _, l in W]); ax[0].invert_yaxis(); ax[0].set_xlabel("cost change vs. reference (%), cluster-bootstrap 95% CI"); ax[0].legend(frameon=False, loc="lower left"); ax[0].set_title("(a) proposed vs. violation-free reference", fontsize=7.5)
rows = []
for line in open(os.path.join("docs/paper_ieee/generated", "summary.md")):
    m = re.match(r"- h2h (\S+) vs (.+?) \+ QP: ([+-][\d.]+)% CI \[([+-][\d.]+), ([+-][\d.]+)\]", line)
    if m: rows.append((m.group(1), m.group(2).replace("$", "").replace("\\lambda{=}0.3", "λ=0.3").replace("Lagrangian ", "Lag. "), float(m.group(3)), float(m.group(4)), float(m.group(5))))
lab = dict(W); cols = {"Lag. λ=0.3": "#1b6ca8", "Lag. dual": "#2a9d8f", "TD3": "#c4661f"}; yy = 0; ticks = []; labs = []
for w, _ in W:
    sub = [r for r in rows if r[0] == w]
    for r in sub:
        ax[1].errorbar(r[2], yy, xerr=[[r[2] - r[3]], [r[4] - r[2]]], fmt="o", color=cols.get(r[1], "k"), ms=3.2, capsize=2, lw=0.9); ticks.append(yy); labs.append(f"{lab[r[0]]}  vs {r[1]}"); yy += 1
    yy += 0.5
ax[1].axvline(0, color="k", lw=0.6); ax[1].set_yticks(ticks); ax[1].set_yticklabels(labs, fontsize=5.8); ax[1].invert_yaxis(); ax[1].set_xlabel("proposed minus baseline (%), day-bootstrap 95% CI"); ax[1].set_title("(b) proposed vs. baselines through the same QP", fontsize=7.5)
plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_forest_v3.pdf")); plt.savefig(os.path.join(a.out, "fig_forest_v3.png"), dpi=170); print("ok")
