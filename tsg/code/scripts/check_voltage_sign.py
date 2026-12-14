"""REVIEW PACK: is the LinDistFlow voltage error one-signed?  (certificate wording: one-sided vs two-sided voltage score)

The deployed score is two-sided, s_v = max_i |v_AC,i - v_LDF,i| (pifsrl/calib.py), and the rows are two-sided (v_min + tau <= v <= v_max - tau).  The paper text
(Sec. VIII 'Calibration problem') writes the one-sided e_t = max_i (v_LDF - v_AC).  This script checks empirically, on real days of both feeders under
full-rate, random and idle proposals, whether v_LDF - v_AC >= 0 at EVERY bus and step (LDF omits the loss term, so for pure charging load it should be),
and reports how close the exact voltage ever comes to the UPPER limit.  If min(v_LDF - v_AC) >= -tol and max(v_AC) << v_max, the one-sided and the two-sided
scores coincide in this study; either way the paper must define the score that the code computes (two-sided).  With V2G/DER back-feed the sign can flip.

    PYTHONPATH=. python scripts/check_voltage_sign.py --feeders ieee33 ieee69 --site jpl --ndays 4 --out docs/study_new/review_pack/voltage_sign.json  [--smoke]
"""
import argparse, datetime as dt, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from pifsrl.env.v2g_env import EnvConfig
from pifsrl.env.sessions import recommended_env_overrides_for_acn, list_acn_dates, ACN_SITE_INFO
from pifsrl.agents.trainer import make_components, _make_ctx
from pifsrl.agents.safe_td3 import TD3Config
from pifsrl.models.world_model import WMConfig
from pifsrl.physics.powerflow import solve_bfs
from pifsrl import calib


def run(feeder, site, ndays, stress=2.0, seed=0):
    csv = f"data/{site}_local_sessions.csv"
    alld = [d for d in list_acn_dates(csv, site) if dt.date.fromisoformat(d).weekday() < 5]
    days = [alld[i] for i in np.linspace(0, len(alld) - 1, ndays).astype(int)]
    ov = recommended_env_overrides_for_acn(site); ov["k_max"] = 54
    ov["ev_load_scale"], ov["real_total_capacity_kw"] = stress, round(ACN_SITE_INFO[site]["total_capacity_kw"] * stress / 3, 1)
    ec = EnvConfig(feeder=feeder, horizon=192, dt_h=0.25, seed=seed, sessions_source="acn_csv", acn_csv_file=csv, acn_site=site, acn_date=days[0], reward_mode="dense",
                   price_source="sce_tou_prime", demand_charge=1.5, allow_discharge=False, allow_reactive=False, **ov)
    env, fbase, _, agent = make_components(ec, TD3Config(use_tightening=False, qp_iters=120), WMConfig(), "cpu")
    wm = calib.train_wm(env, fbase, None, "fbase_only", 0, 0)                                  # analytic LinDistFlow model, no learned residual
    tt = lambda x: torch.as_tensor(np.atleast_2d(np.asarray(x, dtype=np.float32)))
    rng = np.random.default_rng(seed); out = {}
    for name in ("full_rate", "random", "idle"):
        dmin, dmax, vac_max, vac_min, n, n_neg, neg_mag = 1e9, -1e9, 0.0, 9.0, 0, 0, 0.0
        for i, d in enumerate(days):
            env.reset(2000 + i, date=d); done = False
            while not done:
                lo, hi = env.action_bounds()
                act = {"full_rate": hi, "idle": np.zeros_like(hi), "random": lo + rng.random(len(lo)) * (hi - lo)}[name]
                t = min(env.t, env.cfg.horizon - 1); ctx, meta, _ = _make_ctx(env)
                a32 = np.asarray(act, np.float32); p_ev, q_ev = env.split_action(a32)
                pt, qt = env.p_exo[t].copy(), env.q_exo[t].copy()
                pf = solve_bfs(env.feeder, pt - env.A @ p_ev, qt - env.A @ q_ev, v0=env.cfg.v_sub)
                with torch.no_grad():
                    o = wm.predict(tt(a32), tt(pt), tt(qt), tt(env.soc.copy()), tt(meta["cap_pu_h"]), tt(ctx["occupied"]), torch.as_tensor([float(env.price[t])], dtype=torch.float32))
                v_ac = np.asarray(pf.v[0], float); v_ldf = o["v_hat"][0].numpy().astype(float); dv = v_ldf - v_ac
                dmin, dmax = min(dmin, float(dv.min())), max(dmax, float(dv.max())); vac_max, vac_min = max(vac_max, float(v_ac.max())), min(vac_min, float(v_ac.min()))
                n += 1; neg = dv < -1e-7; n_neg += int(neg.any()); neg_mag = max(neg_mag, float((-dv).max()))
                _, _, done, _ = env.step(act)
        out[name] = {"steps": n, "min(v_LDF - v_AC)": dmin, "max(v_LDF - v_AC)": dmax, "steps_with_any_negative_error_below_-1e-7": n_neg, "largest_negative_error": neg_mag,
                     "max_v_AC": vac_max, "min_v_AC": vac_min, "upper_limit": env.cfg.v_max, "lower_limit": env.cfg.v_min,
                     "one_sided_equals_two_sided": bool(n_neg == 0)}
        print(f"[{feeder}/{site}] {name:9s}: v_LDF - v_AC in [{dmin:+.2e}, {dmax:+.2e}] over {n} steps | steps with LDF below AC: {n_neg} | max v_AC {vac_max:.4f} (limit {env.cfg.v_max}) min v_AC {vac_min:.4f} (limit {env.cfg.v_min})", flush=True)
    return {"feeder": feeder, "site": site, "results": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--feeders", nargs="+", default=["ieee33", "ieee69"]); ap.add_argument("--site", default="jpl"); ap.add_argument("--ndays", type=int, default=4)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", required=True); a = ap.parse_args()
    if a.smoke: a.ndays = 1
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = [run(f, a.site, a.ndays) for f in a.feeders]; json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)
