"""Feeder sanity report for the IEEE-33 and IEEE-69 runs (what changes when the study is moved to 69 buses).
Prints, per feeder: topology, base-case minimum voltage, hub buses, LinDistFlow-to-AC error quantiles on collected transitions,
and how hard the network binds under the stress regime (violation of the raw 'uncontrolled' rule, served fraction of the projected rule).
    PYTHONPATH=. python scripts/check_feeders.py --site jpl --ndays 4 --out docs/study_new/feeder_check.json"""
import argparse, datetime as dt, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from pifsrl.env.v2g_env import EnvConfig
from pifsrl.env.sessions import recommended_env_overrides_for_acn, list_acn_dates, ACN_SITE_INFO
from pifsrl.agents.trainer import make_components, run_episode
from pifsrl.agents.baselines import RuleBasedPolicy
from pifsrl.agents.safe_td3 import TD3Config
from pifsrl.models.world_model import WMConfig
from pifsrl.physics.powerflow import solve_bfs
from pifsrl import calib

ap = argparse.ArgumentParser(); ap.add_argument("--site", default="jpl"); ap.add_argument("--ndays", type=int, default=4); ap.add_argument("--stress", type=float, default=2.0)
ap.add_argument("--feeders", nargs="+", default=["ieee33", "ieee69"]); ap.add_argument("--out", required=True); a = ap.parse_args(); torch.set_num_threads(2)
csv = f"data/{a.site}_local_sessions.csv"; alld = [d for d in list_acn_dates(csv, a.site) if dt.date.fromisoformat(d).weekday() < 5]
days = [alld[i] for i in np.linspace(0, len(alld) - 1, a.ndays).astype(int)]; out = {}
for fn in a.feeders:
    ov = recommended_env_overrides_for_acn(a.site); ov["k_max"] = 54
    ov["ev_load_scale"], ov["real_total_capacity_kw"] = a.stress, round(ACN_SITE_INFO[a.site]["total_capacity_kw"] * a.stress / 3, 1)
    ec = EnvConfig(feeder=fn, horizon=192, dt_h=0.25, seed=0, sessions_source="acn_csv", acn_csv_file=csv, acn_site=a.site, acn_date=days[0], reward_mode="dense",
                   price_source="sce_tou_prime", demand_charge=1.5, allow_discharge=False, allow_reactive=False, **ov)
    env, fbase, _, agent = make_components(ec, TD3Config(use_tightening=False, qp_iters=120), WMConfig(), "cpu"); f = env.feeder
    v0 = solve_bfs(f, -f.p_load * ec.load_scale, -f.q_load * ec.load_scale, v0=ec.v_sub).v[0]
    row = {"summary": f.summary(), "hub_buses_1indexed": [int(b) + 2 for b in env.hub_buses], "max_depth": int(f.depth.max()), "n_branch": int(f.n_branch),
           "base_case_vmin_at_load_scale": float(v0.min()), "base_case_vmin_bus": int(np.argmin(v0)) + 2, "load_scale": ec.load_scale,
           "thermal_rating_range_pu": [float(f.s_max.min()), float(f.s_max.max())]}
    tr = calib.collect(env, fbase, days, 500); wm = calib.train_wm(env, fbase, tr, "fbase_only", 0, 0); smax = fbase.s_max.float()
    ev, es = calib.errs(wm, tr, smax)
    row["ldf_error"] = {"v_abs_max_q50": float(ev.quantile(.5)), "v_abs_max_q99": float(ev.quantile(.99)), "v_abs_max_max": float(ev.max()),
                        "s_rating_norm_q50": float(es.quantile(.5)), "s_rating_norm_q99": float(es.quantile(.99)), "s_rating_norm_max": float(es.max())}
    for kind, ag in (("uncontrolled", None), ("safe_uncontrolled", agent)):
        r = [run_episode(env, RuleBasedPolicy(kind, env, seed=1, fbase=fbase), buffer=None, seed=i, collect=False, date=d, agent=ag) for i, d in enumerate(days)]
        row[kind] = {"v_viol_steps_frac": float(np.mean([x["violation_rate"] for x in r])), "v_min": float(np.min([x["v_min"] for x in r])), "served": float(np.mean([x["served_frac"] for x in r])),
                     "cost": float(np.mean([x["total_cost"] for x in r])), "qp_cut_mean": float(np.mean([x.get("qp_cut_mean", 0) for x in r]))}
    out[fn] = row; print(json.dumps(row, indent=1), flush=True)
json.dump(out, open(a.out, "w"), indent=1); print("saved", a.out)
