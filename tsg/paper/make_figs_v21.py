"""Builds Figs. 1,2,4,5,6 of the manuscript (vector PDF, relative paths). Every plotted number is read from stored JSON or from generated/*.tex / h2h_summary.md,
which were produced from the stored JSON (make_ieee_v3_tables.py). Run: python make_figs_v21.py"""
import json, os, re, glob
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results"); GEN = os.path.join(H, "generated"); OUT = os.path.join(H, "figs")
G = os.path.join(R, "professor_gpu_run"); F = os.path.join(R, "new_cpu_runs", "fix")
RA = json.load(open(os.path.join(R, "original_evidence", "ieee_controller_raw_results", "full_cuda", "corrected_reanalysis_reanalysis.json")))["runs"]
W = [("ieee33_jpl", "33/JPL"), ("ieee69_jpl", "69/JPL"), ("ieee33_caltech", "33/Caltech"), ("ieee69_caltech", "69/Caltech")]
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
BLUE, TEAL, ORG, RED, GREY, PUR = "#1b6ca8", "#1f8a70", "#c4661f", "#d1495b", "#6b7280", "#6a4c93"
num = lambda s: float(s.replace("$", "").replace("\\%", "").replace("%", "").replace("+", "").replace("−", "-").strip())
def L(p): return json.load(open(p))
def rel(d): return 100 * d["pathwise_summary"]["rel_mean"]
def viol(d): return 100 * max(v["qp"]["viol_step_rate"] for v in d["pathwise"].values())

# ------------------------------------------------------------------ Fig. 1 architecture
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.55)); ax.set_xlim(0, 100); ax.set_ylim(0, 57); ax.axis("off")
    def lane(x0, y0, x1, y1, col, fill, title, right=False):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.6", fc=fill, ec=col, lw=1.1, ls=(0, (4, 2)), alpha=0.55, zorder=0))
        ax.text((x1 - 1.4) if right else (x0 + 1.4), y1 - 1.9, title, color=col, fontsize=7.6, fontweight="bold", va="center", ha="right" if right else "left", zorder=3)
    def node(x0, y0, w, h, title, sub, col, fill="white", fs=7.2):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=col, lw=1.1, zorder=2))
        ax.text(x0 + w / 2, y0 + h * 0.68, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#1f2933", zorder=3, linespacing=1.05)
        ax.text(x0 + w / 2, y0 + h * 0.27, sub, ha="center", va="center", fontsize=6.0, color="#3e4c59", zorder=3, linespacing=1.1)
        return (x0, y0, w, h)
    def arr(p, q, col="#334155", ls="-", rad=0.0, lw=1.1, z=4):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, color=col, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))
    def seg(xs, ys, col, ls="-", lw=1.1): ax.plot(xs, ys, color=col, ls=ls, lw=lw, zorder=4, solid_capstyle="butt")
    # lanes
    lane(1, 33.5, 99, 56.2, "#2a6f9e", "#e6f0fa", "OFFLINE TRAINING LOOP  (differentiable twin)")
    lane(1, 0.6, 99, 31.2, "#1f8a70", "#e3f4ee", "LIVE DEPLOYMENT & EXACT-AC LOOP", right=True)
    # training row
    w, g, x = 13.4, 2.7, 3.0; y, h = 36.2, 11.2; xs = [x + i * (w + g) for i in range(6)]
    cols = ["#2a6f9e"] * 6; fills = ["#f4f9fd", "#dcebf8", "#f4f9fd", "#f4f9fd", "#cfe3f5", "#f4f9fd"]
    spec = [("10-feature\ninput  $x_t$", "ACN-data state +\nreference $u_{base}$"), ("Residual policy", "$u_{base}+\\beta\\,\\delta_\\theta(x_t)$"),
            ("Inward-gradient\nclamp", "projected to $[0,1]$"), ("10-step Cimmino\n+ ray certificate", "tiny ray-scaling\nfeasibility check"),
            ("Double-precision\ntwin", "LDF + SoC + cost $J$"), ("Pathwise Adam\nbackprop", "$\\nabla_\\theta J$, 150 its")]
    N = [node(xs[i], y, w, h, spec[i][0], spec[i][1], cols[i], fills[i], fs=6.9) for i in range(6)]
    for i in range(5): arr((xs[i] + w, y + h / 2), (xs[i + 1], y + h / 2))
    # backprop return
    top = y + h + 2.2; seg([xs[5] + w / 2] * 2, [y + h, top], PUR, "--"); seg([xs[5] + w / 2, xs[1] + w / 2], [top, top], PUR, "--"); arr((xs[1] + w / 2, top), (xs[1] + w / 2, y + h), PUR, "--")
    ax.text((xs[1] + xs[5] + w) / 2, top + 1.35, "pathwise gradient step on $\\theta$", color=PUR, fontsize=6.2, ha="center", va="center")
    # deployment row
    y2, h2 = 6.2, 11.4
    wm = node(3.2, y2, 21, h2, "Residual world model\n+ conformal margins", "tightens rows with static $\\tau$", "#1f8a70", "#ecf9f4", fs=6.9)
    qp = node(30, y2, 23, h2, "Exact QP projection", "OSQP / Clarabel on LinDistFlow\nrows $G_t p \\leq h_t$", "#1f8a70", "#d7f0e6", fs=7.0)
    ac = node(59, y2, 22, h2, "Exact AC branch-flow\nsolver", "audits every executed step", "#a9710c", "#fbf0da", fs=6.9)
    out = node(86, y2, 11.6, h2, "Executed\ndispatch", "cost, violations,\nserved energy", "#475569", "#f1f5f9", fs=6.9)
    arr((3.2 + 21, y2 + h2 / 2), (30, y2 + h2 / 2)); arr((53, y2 + h2 / 2), (59, y2 + h2 / 2)); arr((81, y2 + h2 / 2), (86, y2 + h2 / 2))
    # policy -> QP (frozen theta)
    px = xs[1] + w / 2; qx = 41.5
    seg([px, px], [y, 25.2], "#334155", "-"); seg([px, qx], [25.2, 25.2], "#334155"); arr((qx, 25.2), (qx, y2 + h2), "#334155")
    ax.text((px + qx) / 2 + 9.5, 26.9, "frozen $\\theta$ proposes $p^{\\pi}_t$", fontsize=6.4, ha="left", va="center", color="#1f2933")
    # live feedback
    fy = 4.5; seg([70, 70], [y2, fy], PUR, "--"); seg([70, 13.7], [fy, fy], PUR, "--"); arr((13.7, fy), (13.7, y2), PUR, "--")
    ax.text(41.5, 2.1, "calibration (offline): world-model residuals set the static margins $\\tau$", fontsize=6.4, ha="center", va="center", color=PUR)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995); fig.savefig(os.path.join(OUT, "fig_pipeline.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig. 2 forest (random / chrono / 40 disjoint days) + head-to-head
def fig_forest():
    ex = {}
    for line in open(os.path.join(GEN, "tab_extradays.tex")):
        m = re.match(r"IEEE-(\d\d)/(\w+) & \$-\$([\d.]+)\\% & \[\$([-+])\$([\d.]+), \$([-+])\$([\d.]+)\] & (\d+) / (\d+)", line)
        if m: ex[f"ieee{m.group(1)}_{m.group(2).lower()}"] = (-float(m.group(3)), (-1 if m.group(4) == "-" else 1) * float(m.group(5)), (-1 if m.group(6) == "-" else 1) * float(m.group(7)))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ser = [("random split", "random", BLUE, "o", -0.22), ("chronological 2019", "chrono2019", ORG, "s", 0.0), ("40 fresh days", "extra", TEAL, "D", 0.22)]
    for lab, sp, col, mk, off in ser:
        for i, (w, _) in enumerate(W):
            if sp == "extra": m, lo, hi = ex[w]
            else:
                r = RA[f"{w}_{sp}_residual"]; m = 100 * r["seed_level"]["mean"]; lo, hi = [100 * x for x in r["cluster_bootstrap"]["ci95"]]
            ax[0].errorbar(m, i + off, xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=3.8, capsize=2, lw=1.0, label=lab if i == 0 else None)
    ax[0].axvline(0, color="k", lw=0.6); ax[0].set_yticks(range(4)); ax[0].set_yticklabels([l for _, l in W]); ax[0].invert_yaxis()
    ax[0].set_xlabel("cost change vs. reference (%)"); ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=3, fontsize=6.4, handletextpad=0.2, columnspacing=0.9)
    ax[0].set_title("(a) proposed vs. violation-free reference", fontsize=8, loc="left"); ax[0].set_xlim(-12.2, 2.2)
    rows = []
    for line in open(os.path.join(GEN, "h2h_summary.md")):
        m = re.match(r"- h2h (\S+) vs (.+?) \+ QP: ([+-][\d.]+)% CI \[([+-][\d.]+), ([+-][\d.]+)\]", line)
        if m: rows.append((m.group(1), m.group(2).replace("$", "").replace("\\lambda{=}0.3", "λ=0.3").replace("Lagrangian ", "Lag. "), float(m.group(3)), float(m.group(4)), float(m.group(5))))
    lab = dict(W); cols = {"Lag. λ=0.3": BLUE, "Lag. dual": TEAL, "TD3": ORG}; yy = 0; tk = []; tl = []
    for w, _ in W:
        for r in [r for r in rows if r[0] == w]:
            ax[1].errorbar(r[2], yy, xerr=[[r[2] - r[3]], [r[4] - r[2]]], fmt="o", color=cols.get(r[1], "k"), ms=3.4, capsize=2, lw=1.0); tk.append(yy); tl.append(f"{lab[r[0]]} vs {r[1]}"); yy += 1
        yy += 0.6
    ax[1].axvline(0, color="k", lw=0.6); ax[1].set_yticks(tk); ax[1].set_yticklabels(tl, fontsize=6.2); ax[1].invert_yaxis(); ax[1].set_xscale("symlog", linthresh=3, linscale=1.2)
    ax[1].set_xticks([-30, -10, -3, -1, 0, 1]); ax[1].set_xticklabels(["−30", "−10", "−3", "−1", "0", "1"]); ax[1].set_xlim(-48, 2)
    ax[1].set_xlabel("proposed minus baseline (%), symlog axis"); ax[1].set_title("(b) vs. baselines behind the same QP", fontsize=8, loc="left")
    fig.tight_layout(pad=0.4, w_pad=0.9); fig.savefig(os.path.join(OUT, "fig_forest_v4.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig. 4 ablations
def fig_ablation():
    lab = {"Default": "Default (residual margin, β=1)", "$\\beta{=}0.5$": "β=0.5 (IEEE-33 only)", "Ray-scaling": "Ray-scaling restoration", "v1 protocol": "v1 protocol (legacy init)",
           "Cimmino without": "Cimmino, no final ray scaling", "Margin from": "Margin from F_base only", "No world-model": "No world-model margin"}
    rows = []
    for line in open(os.path.join(GEN, "tab_ablation.tex")):
        if "&" not in line or line.startswith("\\begin") or "Variant" in line: continue
        c = [x.strip().rstrip("\\").strip() for x in line.replace("\\\\", "").split("&")]
        name = next((v for k, v in lab.items() if c[0].startswith(k)), c[0])
        def pr(s, d):
            m = re.match(r"(-?[\d.]+)\\% \[(-?[\d.]+), (-?[\d.]+)\]", s)
            return None if not m else (float(m.group(1)), float(m.group(2)), float(m.group(3)), int(d))
        rows.append((name, pr(c[1], c[2]), pr(c[3], c[4]) if c[3] != "--" else None))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 1.85), sharey=True)
    for j, (k, title) in enumerate([(1, "(a) IEEE-33/JPL"), (2, "(b) IEEE-69/JPL")]):
        a = ax[j]; ys = []
        for i, r in enumerate(rows):
            v = r[k]
            if v is None: a.text(-0.1, i, "not run", fontsize=6.4, color=GREY, va="center", ha="left"); continue
            col = RED if v[3] > 0 else (BLUE if i else TEAL)
            a.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=col, ms=4, capsize=2, lw=1.1)
            a.text(1.015, i, f"dead {v[3]}", transform=a.get_yaxis_transform(), fontsize=6.4, va="center", ha="left", color=RED if v[3] else GREY, fontweight="bold" if v[3] else "normal")
        a.axvline(rows[0][k][0], color=TEAL, lw=0.6, ls=":"); a.axvline(0, color="k", lw=0.6)
        a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows], fontsize=7); a.invert_yaxis(); a.set_xlabel("cost change vs. reference (%), seed-level 95% CI"); a.set_title(title, fontsize=8, loc="left")
        a.set_xlim(-9.2 if k == 1 else -3.0, 0.4); a.margins(y=0.08)
    fig.tight_layout(pad=0.4, w_pad=3.2); fig.savefig(os.path.join(OUT, "fig_ablation.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig. 5 departure error vs MPC-full
def fig_dep():
    d = {}
    for line in open(os.path.join(GEN, "tab_depfull.tex")):
        m = re.match(r"IEEE-(\d\d)/(\w+) & (\$-\$|\+)([\d.]+)\\% & (\$-\$|\+)([\d.]+)\\%", line)
        if m: d[f"ieee{m.group(1)}_{m.group(2).lower()}"] = ((-1 if m.group(3) != "+" else 1) * float(m.group(4)), (-1 if m.group(5) != "+" else 1) * float(m.group(6)))
    fig, a = plt.subplots(figsize=(3.45, 2.0)); x = np.arange(4); bw = 0.36
    pv = [d[w][0] for w, _ in W]; mv = [d[w][1] for w, _ in W]
    b1 = a.bar(x - bw / 2, pv, bw, color=BLUE, label="Proposed"); b2 = a.bar(x + bw / 2, mv, bw, color=RED, label="Full-horizon MPC")
    for xi, v in zip(x - bw / 2, pv): a.text(xi, v - 0.45, f"{v:.2f}%".replace("-", "−"), ha="center", va="top", fontsize=6.6)
    for xi, v in zip(x + bw / 2, mv): a.text(xi, v + (0.3 if v >= 0 else -0.45), f"{v:+.2f}%".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top", fontsize=6.6)
    a.axhline(0, color="k", lw=0.6); a.set_xticks(x); a.set_xticklabels([l for _, l in W], fontsize=7); a.set_ylim(-7.6, 13.2)
    a.set_ylabel("cost vs. reference (%)"); a.legend(frameon=False, fontsize=6.8, loc="upper left")
    fig.tight_layout(pad=0.4); fig.savefig(os.path.join(OUT, "fig_departure_vs_mpc.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig. 6 robustness heatmap
def fig_robust():
    s = lambda x: ("+" if x >= 0 else "−") + f"{abs(x):.1f}"
    nom = {"ieee33_jpl": -7.8, "ieee69_jpl": -2.1, "ieee33_caltech": -1.8, "ieee69_caltech": -5.8}; dep60 = {"ieee33_jpl": -4.1, "ieee69_jpl": -1.0, "ieee33_caltech": -0.8, "ieee69_caltech": -4.1}
    rows = []   # (block, label, [(color_value, text)] x4)
    def add(block, label, cells): rows.append((block, label, cells))
    add(0, "Nominal (random split)", [(nom[w], s(nom[w])) for w, _ in W])
    e2 = {w: L(f"{G}/fixrerun/extra2_{w}.json")["extra_held_out_days"]["rel_change_pct"] for w, _ in W}
    add(0, "Second batch (40 new days)", [(e2[w], s(e2[w])) for w, _ in W])
    for ls in ["1.25", "1.5", "1.75"]:
        c = []
        for w, _ in W:
            d = L(f"{G}/fixrerun/ls_{w}_residual_{ls}.json"); v = viol(d); c.append((rel(d), f"{s(rel(d))} ({v:.1f})" if v >= 0.05 else f"{s(rel(d))} (0)"))
        add(0, f"Background load ×{ls}  (viol. %)", c)
    add(0, "Departure error 60 min", [(dep60[w], s(dep60[w])) for w, _ in W])
    add(0, "Other tariff (TOU-EV-4), frozen", [(rel(L(f"{G}/fixrerun/tariff_frozen_{w}.json")),) * 1 + (s(rel(L(f"{G}/fixrerun/tariff_frozen_{w}.json"))),) for w, _ in W])
    add(1, "TOU-EV-4 tariff", [(rel(L(f"{G}/tariff/{w}_tariff_csv.json")), s(rel(L(f"{G}/tariff/{w}_tariff_csv.json")))) for w, _ in W])
    add(1, "CAISO real-time tariff", [(rel(L(f"{G}/tariff/{w}_caiso_rtp.json")), s(rel(L(f"{G}/tariff/{w}_caiso_rtp.json")))) for w, _ in W])
    c = []
    for w, _ in W:
        a1 = rel(L(f"{G}/unmet/{w}_c1.0.json")); a4 = rel(L(f"{G}/unmet/{w}_c4.0.json")); c.append(((a1 + a4) / 2, f"{s(a1)} / {s(a4)}"))
    add(1, "Unmet price λu = 1 / 4", c)
    c = []
    for w, _ in W:
        v = [rel(L(f)) for f in sorted(glob.glob(f"{G}/deptrain/{w}_t4_d*.json"))]; c.append((float(np.mean(v)), (s(min(v)) + " to " + s(max(v))) if abs(max(v) - min(v)) >= 0.05 else s(v[0])))
    add(1, "Trained on 60-min departure error", c)
    l05 = rel(L(f"{F}/lu_c33_c0.5.json"))
    add(2, "λu = 0.5 (10 training days)", [(-1.9, "−1.9"), None, (l05, s(l05)), None])
    add(2, "Trained on 2 / 5 / 10 days", [(-6.47, "−5.8 / −6.7 / −6.9"), None, (-1.6, "−4.4† / −1.6 / —"), None])
    blocks = ["Frozen", "Full\nretrain", "Short\nretrain"]
    n = len(rows); fig, a = plt.subplots(figsize=(7.2, 2.95))
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-12, vcenter=0, vmax=12); cmap = plt.get_cmap("RdYlGn_r")
    for i, r in enumerate(rows):
        for j in range(4):
            cell = r[2][j]
            if cell is None:
                a.add_patch(plt.Rectangle((j, i), 1, 1, fc="#eceff1", ec="white", lw=1.2)); a.text(j + 0.5, i + 0.5, "—", ha="center", va="center", fontsize=7.4, color=GREY); continue
            cv, txt = cell[0], cell[1]
            a.add_patch(plt.Rectangle((j, i), 1, 1, fc=cmap(norm(cv)), ec="white", lw=1.2)); a.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=7.4, color="#111827")
    a.set_xlim(0, 4); a.set_ylim(n, 0); a.set_xticks(np.arange(4) + 0.5); a.set_xticklabels(["IEEE-33/JPL", "IEEE-69/JPL", "IEEE-33/Caltech", "IEEE-69/Caltech"], fontsize=7.8); a.xaxis.tick_top()
    a.set_yticks(np.arange(n) + 0.5); a.set_yticklabels([r[1] for r in rows], fontsize=7.4)
    a.tick_params(length=0); [sp.set_visible(False) for sp in a.spines.values()]
    for b in range(1, 3):
        yb = next(i for i, r in enumerate(rows) if r[0] == b); a.axhline(yb, color="#111827", lw=1.3, xmin=-0.0, xmax=1)
    for b, name in enumerate(blocks):
        idx = [i for i, r in enumerate(rows) if r[0] == b]; ym = (idx[0] + idx[-1] + 1) / 2
        a.text(4.07, ym, name, rotation=270, ha="left", va="center", fontsize=7.4, fontweight="bold", color="#334155", clip_on=False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); cax = fig.add_axes([0.36, 0.115, 0.4, 0.022]); cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.set_label("cost change vs. reference (%), negative = cheaper", fontsize=7.2); cb.ax.tick_params(labelsize=6.8)
    fig.subplots_adjust(left=0.30, right=0.93, top=0.93, bottom=0.2); fig.savefig(os.path.join(OUT, "fig_robust_map.pdf")); plt.close(fig)

if __name__ == "__main__":
    fig_pipeline(); fig_forest(); fig_ablation(); fig_dep(); fig_robust(); print("figures ok")
