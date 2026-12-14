"""Regenerate generated/tab_billing.tex, generated/billing_numbers.json and figs/fig_mechanism.pdf from the saved result JSONs.
Run from anywhere:  python paper/make_billing_and_fig.py      (paths are relative to this file)"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results", "new_cpu_runs")
def load(rel):
    p = os.path.join(RES, rel)
    return json.load(open(p)) if os.path.exists(p) else None
def terms(d):
    """mean over seeds of (policy terms - reference terms), plus reference/policy raw terms and totals."""
    r = d["reference"]["terms"]; P = [v["qp"]["terms"] for v in d["pathwise"].values()]
    m = {k: float(np.mean([p[k] for p in P])) for k in r}
    return r, m, len(P)
WORLDS = [("ieee33_jpl", "IEEE-33/JPL"), ("ieee69_jpl", "IEEE-69/JPL"), ("ieee33_caltech", "IEEE-33/Caltech"), ("ieee69_caltech", "IEEE-69/Caltech")]
nums, rows = {}, []
for w, name in WORLDS:
    d = load(f"fix/terms10_{w}.json")
    if d is None or "pathwise_summary" not in d: d = load(f"terms/{w}.json")      # fallback: the 3-seed run
    if d is None or "pathwise_summary" not in d: rows.append(f"{name} & \\multicolumn{{5}}{{c}}{{not run (out of memory)}}\\\\"); continue
    r, m, n = terms(d); dl = {k: m[k] - r[k] for k in r}
    exu = 100 * ((m["total_cost"] - m["cost_unmet"]) / (r["total_cost"] - r["cost_unmet"]) - 1)
    share = 100 * dl["cost_unmet"] / dl["total_cost"]
    lam = ((dl["total_cost"] - dl["cost_unmet"]) / (-dl["unmet_kwh"])) if dl["unmet_kwh"] < 0 else float("nan")   # break-even unmet price: (change in non-unmet cost) / (unmet kWh saved); <= 0 means the saving holds for every price >= 0
    nums[w] = dict(n_seeds=n, d_energy=dl["cost_energy"], d_demand=dl["cost_demand"], d_unmet=dl["cost_unmet"], d_total=dl["total_cost"], unmet_ref=r["unmet_kwh"], unmet_pol=m["unmet_kwh"],
                   unmet_share_pct=share, ex_unmet_pct=exu, breakeven_lambda_u=lam, cost_per_kwh_ref=r["total_cost"] / r["energy_kwh"], cost_per_kwh_pol=m["total_cost"] / m["energy_kwh"],
                   rel_total_pct=100 * (m["total_cost"] / r["total_cost"] - 1))
    sg = lambda x: ("$+$" if x >= 0 else "$-$") + f"{abs(x):.1f}"
    rows.append(f"{name} & {sg(dl['cost_energy'])} & {sg(dl['cost_demand'])} & {sg(dl['cost_unmet'])} & {sg(dl['total_cost'])} & {r['unmet_kwh']:.0f} $\\to$ {m['unmet_kwh']:.0f}\\\\")
ns = sorted({v["n_seeds"] for v in nums.values()}); seedstr = ", ".join(f"{dict(WORLDS)[w]}: {v['n_seeds']}" for w, v in nums.items())
cap = (f"Random-split saving by billing term, learned minus reference, in \\$/episode (20 test days; seeds averaged per case -- {seedstr}; negative = cheaper). Last column: unmet energy in kWh/episode (reference $\\to$ learned).")
tex = ("\\begin{table}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n\\caption{" + cap + "}\\label{tab:billing}\n\\begin{tabular}{@{}lrrrrr@{}}\\toprule\nCase & Energy & Demand & Unmet & Total & Unmet kWh\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open(os.path.join(HERE, "generated", "tab_billing.tex"), "w").write(tex); json.dump(nums, open(os.path.join(HERE, "generated", "billing_numbers.json"), "w"), indent=1)
print(json.dumps(nums, indent=1)[:1500])

# ---- figure ----
conds = [("33/JPL\nmain", "fix/terms10_ieee33_jpl.json"), ("33/JPL\nTOU4*", "tr/tariff_csv.json"), ("33/JPL\nCAISO*", "tr/caiso_rtp.json"),
         ("33/JPL\n$\\lambda_u$=0.5*", "lu/c0.5.json"), ("33/JPL\n$\\lambda_u$=4*", "lu/c4.json"), ("69/JPL\nmain", "fix/terms10_ieee69_jpl.json"), ("33/Cal.\nmain", "fix/terms10_ieee33_caltech.json"), ("69/Cal.\nmain", "fix/terms10_ieee69_caltech.json")]
D, L = [], []
for lab, rel in conds:
    d = load(rel)
    if (d is None or "pathwise_summary" not in d) and rel.startswith("fix/terms10_"): d = load(rel.replace("fix/terms10_", "terms/"))
    if d is None or "pathwise_summary" not in d: continue
    r, m, _ = terms(d); D.append(({k: m[k] - r[k] for k in ("cost_energy", "cost_demand", "cost_unmet")}, 100 * (m["total_cost"] / r["total_cost"] - 1))); L.append(lab)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [2.7, 0.9, 1.0]})
cols = {"cost_unmet": "#0072B2", "cost_demand": "#E69F00", "cost_energy": "#999999"}; lab_ = {"cost_unmet": "Unmet-energy penalty", "cost_demand": "Demand charge", "cost_energy": "Energy charge"}
x = np.arange(len(L)); w_ = 0.26
for j, k in enumerate(["cost_unmet", "cost_demand", "cost_energy"]): ax[0].bar(x + (j - 1) * w_, [d[0][k] for d in D], w_, color=cols[k], label=lab_[k])
for i, d in enumerate(D): ax[0].text(i, max(max(d[0].values()), 0) + 4, f"{d[1]:+.1f}%", ha="center", fontsize=7)
ax[0].axhline(0, color="k", lw=.6); ax[0].set_xticks(x); ax[0].set_xticklabels(L, fontsize=5.5); ax[0].set_ylabel("Change vs. reference (\\$/episode)")
ax[0].set_title("(a) Saving by billing term (label: total)", fontsize=8, loc="left"); ax[0].legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax[0].set_ylim(-60, 62)
lu = []
for c, rel in [(0.5, "lu/c0.5.json"), (2, "de/tr10.json"), (4, "lu/c4.json")]:
    d = load(rel)
    if d is None: continue
    rels = [100 * v["qp"]["vs_ref"]["rel"] for v in d["pathwise"].values()]; lu.append((c, np.mean(rels), np.min(rels), np.max(rels)))
lu = np.array(lu); ax[1].errorbar(lu[:, 0], lu[:, 1], yerr=[lu[:, 1] - lu[:, 2], lu[:, 3] - lu[:, 1]], fmt="o-", color="#0072B2", capsize=2, ms=4)
ax[1].set_xscale("log", base=2); ax[1].set_xticks([0.5, 2, 4]); ax[1].set_xticklabels(["0.5", "2", "4"]); ax[1].axhline(0, color="k", lw=.6)
ax[1].set_xlabel("$\\lambda_u$ (\\$/kWh)"); ax[1].set_ylabel("Cost change vs. reference (%)"); ax[1].set_title("(b) Gain vs. $\\lambda_u$", fontsize=8, loc="left")
# panel (c): break-even view, change in non-unmet cost vs unmet kWh served (all from billing_numbers.json)
xs = np.linspace(0, 20, 50); ax[2].plot(xs, 0.5 * xs, "--", color="#888", lw=.8); ax[2].plot(xs, 2 * xs, "-", color="#888", lw=.8)
ax[2].text(19.5, 0.5 * 19.5 + 1, "$\\lambda_u$=0.5", fontsize=6, ha="right"); ax[2].text(9.8, 2 * 9.8 + 1, "$\\lambda_u$=2", fontsize=6, ha="right", rotation=0)
for (w, name), mk, c in zip(WORLDS, "osD^", ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]):
    if w in nums:
        n_ = nums[w]; ax[2].scatter(n_["unmet_ref"] - n_["unmet_pol"], n_["d_energy"] + n_["d_demand"], marker=mk, color=c, s=18, label=name.replace("IEEE-", ""), zorder=3)
ax[2].axhline(0, color="k", lw=.6); ax[2].set_xlabel("Unmet kWh saved/episode", fontsize=7); ax[2].set_ylabel("$\\Delta$ non-unmet cost (\\$/ep.)", fontsize=7)
ax[2].set_title("(c) Break-even price", fontsize=8, loc="left"); ax[2].legend(frameon=False, fontsize=5.5, loc="lower right"); ax[2].set_xlim(0, 20); ax[2].set_ylim(-50, 40)
plt.tight_layout(); os.makedirs(os.path.join(HERE, "figs"), exist_ok=True); plt.savefig(os.path.join(HERE, "figs", "fig_mechanism.pdf")); print("figure written;", len(L), "conditions")
