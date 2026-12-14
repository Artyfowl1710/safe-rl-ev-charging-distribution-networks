"""Builds generated/tab_depfull.tex and results/replan1_depnoise/summary.json from the 12 depnoise_full_replan1_*.json runs
(full-horizon MPC replanning every step, 60-min departure error, seeds 777/1777/2777)."""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results", "replan1_depnoise")
W = [("ieee33_jpl", "IEEE-33/JPL"), ("ieee69_jpl", "IEEE-69/JPL"), ("ieee33_caltech", "IEEE-33/Caltech"), ("ieee69_caltech", "IEEE-69/Caltech")]
sg = lambda x: ("+" if x >= 0 else "$-$") + f"{abs(x):.2f}\\%"
rows, summ = [], {}
for w, name in W:
    runs = []
    for s in (777, 1777, 2777):
        d = json.load(open(os.path.join(R, f"depnoise_full_replan1_{w}_seed{s}.json"))); m = d["mpc"]["full"]; assert m["replan_every"] == 1
        runs.append(dict(seed=s, mpc_vs_ref=100 * m["vs_ref"]["rel"], prop_vs_ref=100 * d["pathwise_summary"]["rel_mean"], prop_vs_mpc=100 * m["proposed_vs_this"]["rel"], prop_vs_mpc_ci_usd=m["proposed_vs_this"]["ci95"],
                         lp_failures=m["lp_failures"], mpc_viol=m["viol_step_rate"], served_prop=100 * np.mean([v["qp"]["served"] for v in d["pathwise"].values()]), served_ref=100 * d["reference"]["served"]))
    summ[w] = runs; a = lambda k: float(np.mean([r[k] for r in runs]))
    rows.append(f"{name} & {sg(a('prop_vs_ref'))} & {sg(a('mpc_vs_ref'))} & {a('served_prop'):.2f} & {a('served_ref'):.2f}\\\\")
json.dump(summ, open(os.path.join(R, "summary.json"), "w"), indent=1)
tex = ("\\begin{table}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\\caption{Departure-time errors of 60 min against the full-horizon MPC (replanning every step): change in cost against the tuned reference, mean over three error draws (seeds 777, 1777, 2777) on the original 20 test days, and served energy (\\% of requested).}\\label{tab:depfull}\n"
       "\\begin{tabular}{@{}lcccc@{}}\\toprule & \\multicolumn{2}{c}{Cost vs reference} & \\multicolumn{2}{c}{Served (\\%)}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} Case & Proposed & MPC-full & Proposed & Reference\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open(os.path.join(HERE, "generated", "tab_depfull.tex"), "w").write(tex)
allr = [r for v in summ.values() for r in v]
print(tex); print("MPC vs ref range %.2f..%.2f; proposed vs MPC %.2f..%.2f; ci upper max %.1f; fails %d; viol %.1f" % (min(r["mpc_vs_ref"] for r in allr), max(r["mpc_vs_ref"] for r in allr), min(r["prop_vs_mpc"] for r in allr), max(r["prop_vs_mpc"] for r in allr), max(r["prop_vs_mpc_ci_usd"][1] for r in allr), sum(r["lp_failures"] for r in allr), max(r["mpc_viol"] for r in allr)))
