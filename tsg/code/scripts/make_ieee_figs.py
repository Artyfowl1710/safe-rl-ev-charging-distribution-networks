"""Re-draws two paper figures at IEEEtran column sizes from the stored result files.  PYTHONPATH=. python scripts/make_ieee_figs.py"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif", "mathtext.fontset": "cm"})
S, O = "docs/study/", "docs/paper_ieee/figs/"; C = ["#1f5f8b", "#d1495b"]
A = json.load(open(S + "adaptive_conformal_shift.json")); L = A["args"]["l_test"]
g = lambda k: [np.mean(A["by_load"][str(l)]["raw"][k]) for l in L]
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75))
ax[0].plot(L, g("fixed"), "o-", c=C[1], ms=3, label="fixed, whole stream"); ax[0].plot(L, g("fixed_transient500"), "o--", c=C[1], ms=3, alpha=.6, label="fixed, first 500")
ax[0].plot(L, g("aci"), "s-", c=C[0], ms=3, label="ACI"); ax[0].axhline(A["target"], ls=":", c="k", lw=.8)
ax[0].set_xlabel("load (x nominal)"); ax[0].set_ylabel("coverage"); ax[0].set_ylim(0, 1.05); ax[0].legend(frameon=False, fontsize=5, loc="center right")
ax[1].plot(L, g("aci_margin_ratio"), "s-", c=C[0], ms=3, label="ACI / fixed margin"); ax[1].plot(L, [(l / A["args"]["l_cal"]) ** 2 for l in L], ":", c="k", label=r"$(L/L_{\rm cal})^2$")
ax[1].set_xlabel("load (x nominal)"); ax[1].set_ylabel("margin ratio"); ax[1].legend(frameon=False, fontsize=5.5); plt.tight_layout(pad=.4); plt.savefig(O + "fig_conformal_shift.pdf"); plt.close()
d = json.load(open(S + "pgd_res_summary.json")); names = {"jpl_random": "JPL, random", "jpl_chrono2019": "JPL, 2019 chron.", "caltech_random": "Caltech, random", "caltech_chrono2019": "Caltech, 2019 chron."}
fm = {"jpl_random": "jpl_random", "jpl_chrono2019": "jpl_chrono", "caltech_random": "caltech_random", "caltech_chrono2019": "caltech_chrono"}
fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.55))
for a, (k, t) in zip(ax, names.items()):
    r = d[k]; of = json.load(open(S + "oracle_fixed_%s.json" % fm[k]))["oracle_fixed_mean"]; v = [r["ref"], of] + [x["live_qp"] for x in r["runs"]]; c = ["#555", "#999", "#1b6ca8", "#1b6ca8", "#1b6ca8"]
    a.bar(range(5), v, color=c); a.set_ylim(min(v) * 0.9, max(v) * 1.04); a.set_xticks(range(5)); a.set_xticklabels(["ref", "LP", "s0", "s1", "s2"], fontsize=6); a.set_title(t, fontsize=7); a.set_ylabel("\\$/day" if k == "jpl_random" else "")
    for i, x in enumerate(v): a.text(i, x, f"{x:.0f}", ha="center", va="bottom", fontsize=5.5)
plt.tight_layout(pad=.4); plt.savefig(O + "fig_pathwise_closedloop.pdf"); print("ok")
