"""Gradient Observability Ratio (GOR) of the restoration layer, on real days of both feeders.

When a proposed action p violates the tightened rows G p <= h, the layer restores feasibility.  Ray scaling returns alpha(p) p; its Jacobian
satisfies J p = (alpha + p dalpha^T) p ... in particular, at an active row the output is on the face, and the derivative along p is annihilated
(Proposition 1): the learner cannot observe how much to REDUCE a violating proposal.  The Cimmino-averaged projection keeps a tangential/normal
component (Proposition 2).  For each violating (day, slot) we compute the exact Jacobian J = d p~/d p (float64, autograd) and report
    GOR_radial = || J p || / || p||            (0 for pure ray scaling on an active row: the proposal's own direction is invisible)
    sigma_min  = smallest singular value of J restricted to the occupied chargers (0 => some direction is unobservable)
    rank_frac  = numerical rank of J / number of occupied chargers
Proposal: p = gamma * pmax * occ with gamma > 1 so that rows are violated (default 1.5).  pmax ignores the SoC head-room (diagnostic only).

    PYTHONPATH=. python scripts/gor_diagnostic.py --feeders ieee33 ieee69 --site jpl --ndays 6 --out docs/study_new/gor.json   [--smoke]
"""
import argparse, datetime as dt, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from pifsrl.env.v2g_env import EnvConfig
from pifsrl.env.sessions import recommended_env_overrides_for_acn, list_acn_dates, ACN_SITE_INFO
from pifsrl.agents.trainer import make_components
from pifsrl.agents.safe_td3 import TD3Config
from pifsrl.models.world_model import WMConfig
from pifsrl.diffenv import extract_day, pad_batch, scale_to_rows, project_pgd


def jac_stats(restore, p, G, h):
    """Exact Jacobian of `restore` at p (K,), statistics on the occupied coordinates."""
    f = lambda x: restore(x.unsqueeze(0), G.unsqueeze(0), h.unsqueeze(0))[0]
    J = torch.autograd.functional.jacobian(f, p)                       # (K,K)
    idx = (p > 1e-9).nonzero().squeeze(1)
    Jo = J[idx][:, idx]
    sv = torch.linalg.svdvals(Jo)
    return {"gor_radial": float((Jo @ p[idx]).norm() / p[idx].norm()),
            "mean_gain": float(Jo.norm() / np.sqrt(len(idx))),
            "sigma_min": float(sv.min()), "sigma_max": float(sv.max()),
            "rank_frac": float((sv > 1e-6 * sv.max().clamp_min(1e-12)).sum() / len(idx))}


def run(feeder, site, ndays, gamma, steps_per_day, stress=2.0, seed=0):
    csv = f"data/{site}_local_sessions.csv"
    alld = [d for d in list_acn_dates(csv, site) if dt.date.fromisoformat(d).weekday() < 5]
    days = [alld[i] for i in np.linspace(0, len(alld) - 1, ndays).astype(int)]
    ov = recommended_env_overrides_for_acn(site); ov["k_max"] = 54
    ov["ev_load_scale"], ov["real_total_capacity_kw"] = stress, round(ACN_SITE_INFO[site]["total_capacity_kw"] * stress / 3, 1)
    ec = EnvConfig(feeder=feeder, horizon=192, dt_h=0.25, seed=seed, sessions_source="acn_csv", acn_csv_file=csv, acn_site=site, acn_date=days[0], reward_mode="dense",
                   price_source="sce_tou_prime", demand_charge=1.5, allow_discharge=False, allow_reactive=False, **ov)
    env, fbase, _, agent = make_components(ec, TD3Config(use_tightening=False, qp_iters=120), WMConfig(), "cpu")
    rest = {"ray_scaling": lambda p, G, h: scale_to_rows(p, G, h)[0],
            "cimmino_pgd10": lambda p, G, h: project_pgd(p, G, h, torch.zeros_like(p), p.detach().clone() * 10 + 1.0, n_steps=10)[0]}
    rows = {k: [] for k in rest}; n_total = n_viol = 0
    rng = np.random.default_rng(seed)
    for i, d in enumerate(days):
        D = extract_day(env, fbase, 3000 + i, date=d); b = pad_batch([D]); T, K = b["T"], b["K"]
        cand = [t for t in range(T) if float(b["occ"][0, t].sum()) >= 2]
        for t in rng.permutation(cand)[:steps_per_day]:
            n_total += 1
            p = (gamma * b["rate"][0, t] * b["occ"][0, t]).double(); G, h = b["G"][0, t].double(), b["h"][0, t].double()
            if not bool((G @ p > h + 1e-9).any()): continue
            n_viol += 1
            for k, fn in rest.items():
                # the box for the Cimmino variant is the proposal itself (no head-room): keeps the comparison to the same inputs
                if k == "cimmino_pgd10": fn = (lambda pp, GG, hh, p0=p: project_pgd(pp, GG, hh, torch.zeros_like(pp), p0.unsqueeze(0), n_steps=10)[0])
                rows[k].append(jac_stats(fn, p, G, h))
    summ = {k: {m: {"mean": float(np.mean([r[m] for r in v])), "median": float(np.median([r[m] for r in v])), "min": float(np.min([r[m] for r in v]))} for m in v[0]}
            for k, v in rows.items() if v}
    return {"feeder": feeder, "n_slots_sampled": n_total, "n_violating": n_viol, "gamma": gamma, "summary": summ}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--feeders", nargs="+", default=["ieee33", "ieee69"]); ap.add_argument("--site", default="jpl")
    ap.add_argument("--ndays", type=int, default=6); ap.add_argument("--steps-per-day", type=int, default=12); ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", required=True); a = ap.parse_args()
    if a.smoke: a.ndays, a.steps_per_day = 2, 4
    torch.set_num_threads(2); T0 = time.time(); out = {}
    for fn in a.feeders:
        out[fn] = run(fn, a.site, a.ndays, a.gamma, a.steps_per_day); print(json.dumps(out[fn], indent=1), flush=True)
    out["total_wall_s"] = round(time.time() - T0, 1); json.dump(out, open(a.out, "w"), indent=1); print("saved", a.out, out["total_wall_s"], "s")
