"""Regenerates generated/tab_robust.tex from stored JSONs (relative paths). Rows 'Nominal' and 'Departure error 60 min' are carried over from the original all_runs table."""
import json, os, glob, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results")
G = os.path.join(R, "professor_gpu_run"); F = os.path.join(R, "new_cpu_runs", "fix")
W = ["ieee33_jpl", "ieee69_jpl", "ieee33_caltech", "ieee69_caltech"]
def L(p): return json.load(open(p))
def rel(d): return 100 * d["pathwise_summary"]["rel_mean"]
def viol(d): return 100 * max(v["qp"]["viol_step_rate"] for v in d["pathwise"].values())
def s(x): return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.1f}"
def rng(xs): a, b = min(xs), max(xs); return s(a) + " to " + s(b) if abs(a - b) >= 0.05 else s(a)
rows = []
nom = {"ieee33_jpl": -7.8, "ieee69_jpl": -2.1, "ieee33_caltech": -1.8, "ieee69_caltech": -5.8}
dep60 = {"ieee33_jpl": -4.1, "ieee69_jpl": -1.0, "ieee33_caltech": -0.8, "ieee69_caltech": -4.1}
rows.append("& Nominal (random split) & " + " & ".join(s(nom[w]) for w in W) + r" \\")
e2 = {w: L(f"{G}/fixrerun/extra2_{w}.json")["extra_held_out_days"]["rel_change_pct"] for w in W}
rows.append("& Second batch (40 new days) & " + " & ".join(s(e2[w]) for w in W) + r" \\")
for ls in ["1.25", "1.5", "1.75"]:
    c = []
    for w in W:
        d = L(f"{G}/fixrerun/ls_{w}_residual_{ls}.json"); c.append(f"{s(rel(d))} ({viol(d):.1f})".replace("(0.0)", "(0)"))
    rows.append(f"& Background load ${ls}\\times$ & " + " & ".join(c) + r" \\")
rows.append("& Departure error 60~min & " + " & ".join(s(dep60[w]) for w in W) + r" \\")
rows.append("& Other tariff (TOU-EV-4) & " + " & ".join(s(rel(L(f"{G}/fixrerun/tariff_frozen_{w}.json"))) for w in W) + r" \\\midrule")
fr = len(rows) - 1
r2 = []
r2.append("& TOU-EV-4 tariff & " + " & ".join(s(rel(L(f"{G}/tariff/{w}_tariff_csv.json"))) for w in W) + r" \\")
r2.append("& CAISO real-time tariff & " + " & ".join(s(rel(L(f"{G}/tariff/{w}_caiso_rtp.json"))) for w in W) + r" \\")
r2.append(r"& Unmet price $\lambda_u=1$ / $4$ & " + " & ".join(s(rel(L(f"{G}/unmet/{w}_c1.0.json"))) + " / " + s(rel(L(f"{G}/unmet/{w}_c4.0.json"))) for w in W) + r" \\")
r2.append("& Trained on 60~min departure error & " + " & ".join(rng([rel(L(f)) for f in sorted(glob.glob(f"{G}/deptrain/{w}_t4_d*.json"))]) for w in W) + r" \\\midrule")
r3 = [r"& $\lambda_u=0.5$ (10 days) & $-$1.9 & --- & " + s(rel(L(f"{F}/lu_c33_c0.5.json"))) + r" & --- \\",
      r"& Trained on 2 / 5 / 10 days & $-$5.8 / $-$6.7 / $-$6.9 & --- & $-$4.4$^\dagger$ / $-$1.6 / --- & --- \\"]
cap = (r"Robustness map: cost change of the learned policy against the reference rule (\%; negative = cheaper), all behind the QP, 20 test days. Frozen block: saved policies from the main study, evaluated under the stress (load rows give the exact-AC violation-step rate in \% in parentheses; other rows have zero violations). "
       r"Full-retraining block: policies retrained under the new condition with the full protocol (30 training days, ten seeds, reference re-tuned, zero violations). Short-retraining block: IEEE-33 only, 10 training days or fewer, two seeds, indicative. Departure-error training: range over three noise draws. $^\\dagger$ vs.\ a weaker re-tuned reference. --- = not run.")
t = ("\\begin{table*}[!t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\\caption{" + cap + "}\\label{tab:robust}\n"
     "\\begin{tabular}{@{}llcccc@{}}\\toprule & Condition & IEEE-33/JPL & IEEE-69/JPL & IEEE-33/Caltech & IEEE-69/Caltech \\\\\\midrule\n"
     "\\multirow{" + str(len(rows)) + "}{*}{\\rotatebox{90}{Frozen}}\n" + "\n".join(rows) + "\n"
     "\\multirow{4}{*}{\\rotatebox{90}{\\shortstack{Full\\\\retrain}}}\n" + "\n".join(r2) + "\n"
     "\\multirow{2}{*}{\\rotatebox{90}{\\shortstack{Short\\\\retrain}}}\n" + "\n".join(r3) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
open(os.path.join(H, "generated", "tab_robust.tex"), "w").write(t); print(t)
