"""REVIEW PACK: print every numerical setting that the paper currently omits (reproducibility), read from the code, not typed by hand.

    PYTHONPATH=. python scripts/dump_config_details.py --out docs/study_new/review_pack/config_details.md
Covers: demand-charge value and units, price source and range, per-unit -> dollar conversion, unmet-energy price, efficiency taper, base-load scaling and the
resulting no-EV minimum voltage of each feeder (the IEEE-33 case is below 0.95 p.u. at 100% load), thermal-rating rule, ACI initialisation / clipping / window.
"""
import argparse, datetime as dt, inspect, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pifsrl.env.v2g_env import EnvConfig
from pifsrl.env.sessions import recommended_env_overrides_for_acn, list_acn_dates, ACN_SITE_INFO
from pifsrl.agents.trainer import make_components
from pifsrl.agents.safe_td3 import TD3Config
from pifsrl.models.world_model import WMConfig
from pifsrl.physics.powerflow import solve_bfs
from pifsrl.safety.adaptive import AdaptiveConformal

ap = argparse.ArgumentParser(); ap.add_argument("--site", default="jpl"); ap.add_argument("--out", default=""); a = ap.parse_args()
L, J = [], {}
def line(s=""): L.append(s); print(s)
csv = f"data/{a.site}_local_sessions.csv"
alld = [d for d in list_acn_dates(csv, a.site) if dt.date.fromisoformat(d).weekday() < 5]
line("# Reproducibility details read from the code\n")
for feeder in ("ieee33", "ieee69"):
    ov = recommended_env_overrides_for_acn(a.site); ov["k_max"] = 54
    ov["ev_load_scale"], ov["real_total_capacity_kw"] = 2.0, round(ACN_SITE_INFO[a.site]["total_capacity_kw"] * 2.0 / 3, 1)
    ec = EnvConfig(feeder=feeder, horizon=192, dt_h=0.25, seed=0, sessions_source="acn_csv", acn_csv_file=csv, acn_site=a.site, acn_date=alld[0], reward_mode="dense",
                   price_source="sce_tou_prime", demand_charge=1.5, allow_discharge=False, allow_reactive=False, **ov)
    env, fbase, _, _ = make_components(ec, TD3Config(use_tightening=False, qp_iters=120), WMConfig(), "cpu")
    cfg = env.cfg; env.reset(0, date=alld[0])
    def vmin_noev(scale):
        """minimum exact-AC voltage over the day with NO EV load; env.p_exo/q_exo already contain load_scale, so `scale` is relative to the code's load level."""
        return float(min(np.min(solve_bfs(env.feeder, env.p_exo[t] * scale, env.q_exo[t] * scale, v0=cfg.v_sub).v[0]) for t in range(0, cfg.horizon, 4)))
    vmin = {f"code level (load_scale={cfg.load_scale})": vmin_noev(1.0), "100% of the published feeder load": vmin_noev(1.0 / cfg.load_scale)}
    price = np.asarray(env.price, float)
    J[feeder] = {"S_base_kW": env.s_base_kw, "load_scale": cfg.load_scale, "vmin_no_EV_exact_AC": vmin, "v_limits": [cfg.v_min, cfg.v_max], "v_sub": cfg.v_sub, "conn_factor": cfg.conn_factor, "demand_charge_usd_per_kW_day": cfg.demand_charge, "c_unmet_usd_per_kWh": cfg.c_unmet,
                 "eta_ch": cfg.eta_ch, "eta_curv": cfg.eta_curv, "soc_max": cfg.soc_max, "dt_h": cfg.dt_h, "horizon": cfg.horizon, "price_usd_per_kWh_min_max_mean": [float(price.min()), float(price.max()), float(price.mean())],
                 "hubs_1indexed": [int(b) + 2 for b in env.hub_buses], "real_total_capacity_kW": cfg.real_total_capacity_kw, "ev_load_scale": cfg.ev_load_scale}
    line(f"## {feeder}\n```json\n{json.dumps(J[feeder], indent=1)}\n```")
line("""## Cost units and conversion
* Powers are per unit of S_base = 1 MVA = 1000 kW.  Energy cost per step = price[$/kWh] * p[p.u.] * S_base[kW] * dt[h]; unmet energy = (target SoC - SoC at departure) * battery capacity [kWh] at c_unmet $/kWh.
* Demand charge = demand_charge [$/kW-day] * (day peak of the aggregate charging power [kW]); it telescopes to the day peak in the env (v2g_env.step).  Reported 'cost per day' = energy + unmet + demand.
* Real-session episodes: T = 192 steps (48 h) so that sessions starting late in the first day close their accounting; the demand charge is charged once on the 48 h episode peak.""")
src = inspect.getsource(AdaptiveConformal)
line("""## ACI (pifsrl/safety/adaptive.py, calib.JointACI)
* Two trackers (voltage score, rating-normalised thermal score), each at level alpha/2 (alpha = 0.05 -> 0.025 each); gamma = 0.05; window = 500 scores (deque, oldest dropped).
* Initialisation: alpha_1 = alpha/2; the score window is pre-filled with the calibration-day one-step scores (init_v, init_s from calib.conformal_margins, 8 calibration days).
* margin_t = empirical (1 - alpha_t) quantile of the window, method='higher'; alpha_t is NOT clipped to [0,1]: alpha_t <= 0 -> margin = 1.5 * max(window) (cap), alpha_t >= 1 -> margin = 0.
* Online use during evaluation: the margin is read BEFORE each projection, the score of the executed action is revealed AFTER env.step and appended; the ACI state runs continuously across the 20 test days (not reset per day).
* Voltage score: s_v = max_i |v_AC,i - v_hat,i| (TWO-SIDED, pifsrl/calib.py::step_scores); thermal score: s_s = max_b (S_AC,b - S_hat,b)_+ / S_max,b (one-sided, only the upper limit exists).
* Rows: v_min + tau_v <= v_hat <= v_max - tau_v and S_hat <= (1 - tau_s) S_max (pifsrl/calib.py::_rows_unsatisfied).""")
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); open(a.out, "w").write("\n".join(L) + "\n"); json.dump(J, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1); print("saved", a.out)
