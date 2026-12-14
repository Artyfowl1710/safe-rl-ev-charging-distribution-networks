"""Walk every e2e-style result JSON under ../results and write consolidated CSVs for human analysis.
Usage: python build_tables.py   (run from this folder)   -> all_runs.csv, per_day_costs.csv, baselines_long.csv"""
import json, os, glob, csv, numpy as np
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
runs, perday, base = [], [], []
def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d: return default
        d = d[k]
    return d
for f in sorted(x for x in glob.glob(os.path.join(root, "**", "*.json"), recursive=True) if "_superseded" not in x):
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict) or "pathwise" not in d or "reference" not in d: continue
    rel = os.path.relpath(f, root); c = d.get("config", {}) or {}
    ps = d.get("pathwise_summary") or {}
    pv = [v.get("qp") for v in d["pathwise"].values() if isinstance(v, dict) and isinstance(v.get("qp"), dict) and "mean" in v["qp"]]
    if not pv: continue
    sa = ps.get("seed_avg_vs_ref", {}) or {}
    refc = d["reference"].get("mean")
    polc = float(np.mean([p["mean"] for p in pv]))
    runs.append(dict(file=rel, feeder=c.get("feeder"), site=c.get("site"), price_source=c.get("price_source", d.get("price_source")),
        load_scale=c.get("load_scale", d.get("load_scale")), dep_noise_steps=c.get("dep_noise", d.get("dep_noise_steps")),
        train_dep_noise=c.get("train_dep_noise"), c_unmet=c.get("c_unmet"), train_days=c.get("train"), test_days=c.get("test"),
        margin=c.get("margin"), refine_steps=c.get("refine_steps"), refine_mode=c.get("refine_mode"),
        n_seeds=len(pv), ref_cost=refc, policy_cost=polc, rel_pct=100 * (polc / refc - 1) if refc else None,
        seed_sd_pct=100 * ps["rel_sd"] if "rel_sd" in ps else None, ci95_diff_lo_usd=(sa.get("ci95") or [None, None])[0], ci95_diff_hi_usd=(sa.get("ci95") or [None, None])[1],
        days_better=sa.get("days_better"), days_worse=sa.get("days_worse"),
        max_viol_step_rate=max(p.get("viol_step_rate", 0) for p in pv), served_policy=float(np.mean([p["served"] for p in pv])) if "served" in pv[0] else None,
        served_ref=d["reference"].get("served"), qp_cut_policy=float(np.mean([p["qp_cut_mean"] for p in pv])) if "qp_cut_mean" in pv[0] else None,
        qp_cut_ref=d["reference"].get("qp_cut_mean")))
    ref_pd = d["reference"].get("per_day")
    if ref_pd:
        for i, x in enumerate(ref_pd): perday.append(dict(file=rel, method="reference", seed="", day_index=i, cost=x))
    for sk, v in d["pathwise"].items():
        q = v.get("qp") if isinstance(v, dict) else None
        if q and q.get("per_day"):
            for i, x in enumerate(q["per_day"]): perday.append(dict(file=rel, method="proposed", seed=sk, day_index=i, cost=x))
    for name, b in (d.get("baselines") or {}).items():
        if not isinstance(b, dict): continue
        items = b.items() if not ("mean" in b) else [("", b)]
        for k, v in items:
            if not isinstance(v, dict): continue
            for stage in ([("", v)] if "mean" in v else [(s, v[s]) for s in v if isinstance(v[s], dict) and "mean" in v[s]]):
                x = stage[1]; base.append(dict(file=rel, baseline=name, variant=k, stage=stage[0], cost=x.get("mean"), served=x.get("served"),
                    viol_step_rate=x.get("viol_step_rate"), qp_cut_mean=x.get("qp_cut_mean")))
    for name, b in ((d.get("mpc") or {}).items()):
        if isinstance(b, dict) and "mean" in b:
            base.append(dict(file=rel, baseline="mpc", variant=name, stage="", cost=b["mean"], served=b.get("served"), viol_step_rate=b.get("viol_step_rate"), qp_cut_mean=b.get("qp_cut_mean")))
def w(name, rows):
    if not rows: return
    keys = list(rows[0].keys()); [keys.append(k) for r in rows for k in r if k not in keys]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print(name, len(rows), "rows")
w("all_runs.csv", runs); w("per_day_costs.csv", perday); w("baselines_long.csv", base)
