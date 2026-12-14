"""REVIEW PACK: Jacobian of the FULL deployed restoration pipeline (not just one Cimmino step).

Reviewer question: Proposition 2 is stated for ONE averaged step with a fixed violated set, away from the box.  The operator actually used in the twin is
10 Cimmino iterations (changing violated sets) + box clipping + a FINAL ray-scaling 'certificate'.  Does the final ray scaling re-create the radial null
space (Proposition 1) whenever it activates?  This script measures, on real days of both feeders and only on slots where the rows are violated:

    pipelines
      ray                      uniform ray scaling alone                                  (Proposition 1)
      cimmino1_step            ONE averaged step, no box, no certificate                  (what Proposition 2 literally covers)
      cimmino10_nocert         10 iterations + box, NO final ray scaling
      cimmino10_full           10 iterations + box + final ray scaling   <- the deployed operator
    proposals
      boxed   p = rate * occ  (u = 1: the reference rule's full-rate proposal that the policy starts from; box = rate, so clipping can act)
      over    p = gamma * rate * occ with gamma>1 and box = the proposal itself (as in scripts/gor_diagnostic.py, comparable to Table VII)

    statistics per pipeline (violating slots only):   GOR_radial = ||J p||/||p||,  Jacobian gain,  sigma_min,
                                                      cert_active = share of slots where the FINAL ray scale alpha < 1 - 1e-9 (the certificate changed the output)

    PYTHONPATH=. python scripts/gor_full_pipeline.py --feeders ieee33 ieee69 --site jpl --ndays 6 --out docs/study_new/review_pack/gor_full.json   [--smoke]
"""
import argparse, datetime as dt, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from pifsrl.env.v2g_env import EnvConfig
from pifsrl.env.sessions import recommended_env_overrides_for_acn, list_acn_dates, ACN_SITE_INFO
from pifsrl.agents.trainer import make_components
from pifsrl.agents.safe_td3 import TD3Config
from pifsrl.models.world_model import WMConfig
from pifsrl.diffenv import extract_day, pad_batch, scale_to_rows, project_pgd
from gor_diagnostic import jac_stats


def pipelines(box):
    z = lambda p: torch.zeros_like(p)
    return {
        "ray": lambda p, G, h: scale_to_rows(p, G, h)[0],
        "cimmino1_step": lambda p, G, h: project_pgd(p, G, h, z(p) - 1e9, z(p) + 1e9, n_steps=1, final_ray=False)[0],
        "cimmino10_nocert": lambda p, G, h: project_pgd(p, G, h, z(p), box.unsqueeze(0), n_steps=10, final_ray=False)[0],
        "cimmino10_full": lambda p, G, h: project_pgd(p, G, h, z(p), box.unsqueeze(0), n_steps=10, final_ray=True)[0],
    }


def cert_alpha(p, G, h, box):
    """final ray-scale factor applied by the certificate after the 10 Cimmino iterations (1 = certificate inactive)."""
    q, _ = project_pgd(p.unsqueeze(0), G.unsqueeze(0), h.unsqueeze(0), torch.zeros_like(p).unsqueeze(0), box.unsqueeze(0), n_steps=10, final_ray=False)
    return float(scale_to_rows(q, G.unsqueeze(0), h.unsqueeze(0))[1])


def run(feeder, site, ndays, steps_per_day, gammas, stress=2.0, seed=0):
    csv = f"data/{site}_local_sessions.csv"
    alld = [d for d in list_acn_dates(csv, site) if dt.date.fromisoformat(d).weekday() < 5]
    days = [alld[i] for i in np.linspace(0, len(alld) - 1, ndays).astype(int)]
    ov = recommended_env_overrides_for_acn(site); ov["k_max"] = 54
    ov["ev_load_scale"], ov["real_total_capacity_kw"] = stress, round(ACN_SITE_INFO[site]["total_capacity_kw"] * stress / 3, 1)
    ec = EnvConfig(feeder=feeder, horizon=192, dt_h=0.25, seed=seed, sessions_source="acn_csv", acn_csv_file=csv, acn_site=site, acn_date=days[0], reward_mode="dense",
                   price_source="sce_tou_prime", demand_charge=1.5, allow_discharge=False, allow_reactive=False, **ov)
    env, fbase, _, agent = make_components(ec, TD3Config(use_tightening=False, qp_iters=120), WMConfig(), "cpu")
    rng = np.random.default_rng(seed); out = {}
    for mode, gam in [("boxed", 1.0)] + [("over", g) for g in gammas]:
        rows = {k: [] for k in ("ray", "cimmino1_step", "cimmino10_nocert", "cimmino10_full")}; cert, n_tot, n_v = [], 0, 0
        for i, d in enumerate(days):
            D = extract_day(env, fbase, 3000 + i, date=d); b = pad_batch([D]); T = b["T"]
            cand = [t for t in range(T) if float(b["occ"][0, t].sum()) >= 2]
            for t in rng.permutation(cand)[:steps_per_day]:
                n_tot += 1
                rate = (b["rate"][0, t] * b["occ"][0, t]).double(); G, h = b["G"][0, t].double(), b["h"][0, t].double()
                p = (gam * rate).clone(); box = rate if mode == "boxed" else p.clone()
                if not bool((G @ p > h + 1e-9).any()): continue
                n_v += 1; cert.append(cert_alpha(p, G, h, box))
                for k, fn in pipelines(box).items():
                    rows[k].append(jac_stats(fn, p, G, h))
        summ = {k: {m: {"mean": float(np.mean([r[m] for r in v])), "median": float(np.median([r[m] for r in v])), "min": float(np.min([r[m] for r in v]))} for m in v[0]}
                for k, v in rows.items() if v}
        c = np.array(cert) if cert else np.array([1.0])
        out[f"{mode}_gamma{gam}"] = {"n_slots_sampled": n_tot, "n_violating": n_v, "summary": summ, "cert_active_share": float((c < 1 - 1e-9).mean()),
                                     "cert_alpha_mean_when_active": float(c[c < 1 - 1e-9].mean()) if (c < 1 - 1e-9).any() else 1.0}
        print(f"[{feeder}/{site}] {mode} gamma={gam}: violating slots {n_v}/{n_tot}; final ray scaling active on {out[f'{mode}_gamma{gam}']['cert_active_share']*100:.1f}% of them | GOR_radial mean "
              + " | ".join(f"{k} {summ[k]['gor_radial']['mean']:.3g}" for k in summ), flush=True)
    return {"feeder": feeder, "site": site, "results": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--feeders", nargs="+", default=["ieee33", "ieee69"]); ap.add_argument("--site", default="jpl")
    ap.add_argument("--ndays", type=int, default=6); ap.add_argument("--steps-per-day", type=int, default=12); ap.add_argument("--gammas", type=float, nargs="*", default=[1.5])
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", required=True); a = ap.parse_args()
    if a.smoke: a.ndays, a.steps_per_day = 2, 3
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = [run(f, a.site, a.ndays, a.steps_per_day, a.gammas) for f in a.feeders]
    json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)
