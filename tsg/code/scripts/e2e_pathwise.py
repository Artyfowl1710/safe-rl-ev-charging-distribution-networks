"""End-to-end pathwise safe learning (items 8-10 of the revision plan) with an optional conformal certificate.

  * --feeder ieee33|ieee69          feeder (item 10)
  * --margin none|fbase|residual    'none' reproduces the earlier modular setting (small fixed twin margin, QP without tightening);
                                    'fbase' / 'residual' train the policy in the twin with the SAME calibrated conformal margins that the deployed
                                    safety layer uses, and (residual) with the grid-only N_theta voltage offset in the live QP  (item 8: end-to-end)
  * --nseeds N                      number of independent policy seeds (item 9: use >= 5; the full runner uses 10)
  * --cert                          online ACI certificate (Theorem 1): learned seeds, the tuned reference and a RANDOM policy are all run through the
                                    safety layer whose margins are refreshed by ACI; empirical joint violation frequency is compared with its bound
  * --save-policies DIR / --load-policies DIR --eval-only   train once, certify anywhere: policies trained on one feeder are evaluated zero-shot on another
  * --device cpu|cuda               device of the differentiable twin (live evaluation is always CPU)

  REVIEW-PACK additions (see docs/REVIEW_PACK.md):
  * --mpc [--mpc-horizons 1 4 16 0]   myopic / short-horizon / full receding-horizon LP baselines (pifsrl/mpc.py) through the SAME QP and exact-AC evaluation
  * --heuristics                      extra online heuristics behind the QP (ToU-greedy, Optimal-Available peak shaving)
  * --dep-noise SIGMA                 departure-time uncertainty: controllers BELIEVE a dwell time perturbed by N(0, SIGMA) steps (physics unchanged)
  * --restore pgd_nocert              training twin without the final ray-scaling certificate (Jacobian / ablation study)

    PYTHONPATH=. python scripts/e2e_pathwise.py --feeder ieee33 --site jpl --margin residual --nseeds 10 --cert --out docs/study_new/e2e_ieee33_jpl_random_residual.json
"""
import argparse, copy, datetime as dt, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from scipy import stats as sps
from pifsrl.env.v2g_env import EnvConfig
from pifsrl.env.sessions import recommended_env_overrides_for_acn, list_acn_dates, ACN_SITE_INFO
from pifsrl.agents.trainer import run_episode, make_components
from pifsrl.agents.baselines import RuleBasedPolicy
from pifsrl.agents.safe_td3 import TD3Config
from pifsrl.models.world_model import WMConfig
from pifsrl.diffenv import extract_day, pad_batch, rollout_cost
from pifsrl import calib
from pifsrl.stats import paired_day_stats, summarise_pathwise
from pifsrl.td3_baseline import train_td3, TD3Live
from pifsrl.e2e import ResMLP, LivePolicy, RandomPolicy, Setup, set_margin, run_live
from pifsrl.mpc import HorizonMPC, DepNoise

ap = argparse.ArgumentParser()
ap.add_argument("--feeder", default="ieee33"); ap.add_argument("--site", default="jpl"); ap.add_argument("--chrono", default="", help="e.g. 2019 for the strict chronological split")
ap.add_argument("--train", type=int, default=30); ap.add_argument("--test", type=int, default=20); ap.add_argument("--ndays", type=int, default=50)
ap.add_argument("--iters", type=int, default=150); ap.add_argument("--nseeds", type=int, default=5); ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--stress", type=float, default=2.0); ap.add_argument("--demand", type=float, default=1.5); ap.add_argument("--beta-res", type=float, default=1.0, help="residual gain; v3 default 1.0 (pilot: -6.70% vs -5.01% at 0.5, same 0 violations); v1 used 0.5"); ap.add_argument("--pgd-steps", type=int, default=10)
ap.add_argument("--margin", default="residual", choices=["none", "fbase", "residual"]); ap.add_argument("--alpha-cal", type=float, default=0.01)
ap.add_argument("--ncal", type=int, default=8); ap.add_argument("--nwm", type=int, default=16); ap.add_argument("--wm-steps", type=int, default=1500); ap.add_argument("--wm-seed", type=int, default=0)
ap.add_argument("--ref-kind", default="auto", help="auto = tune on training days; or force the reference rule used when the saved policies were trained, e.g. safe_uncontrolled | edf_cap_0.6 (use with --eval-only; avoids --caps hacks)")
ap.add_argument("--refine-steps", type=int, default=0, help="FORESIGHT upper bound: fine-tune a copy of the policy per test day on the twin rollout of that realised day (not deployable)"); ap.add_argument("--refine-mode", default="self", choices=["self","recent"], help="recent = DEPLOYABLE: refine on the K most recent strictly earlier days"); ap.add_argument("--refine-k", type=int, default=5); ap.add_argument("--refine-lr", type=float, default=1e-3)
ap.add_argument("--cert", action="store_true"); ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05, 0.01]); ap.add_argument("--cert-seeds", type=int, default=2)
ap.add_argument("--aci-gamma", type=float, default=0.05); ap.add_argument("--aci-window", type=int, default=500)
ap.add_argument("--oracle", action="store_true", help="also run the corrected perfect-foresight LP on the test days (slow)")
ap.add_argument("--save-policies", default=""); ap.add_argument("--load-policies", default=""); ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--restore", default="pgd", choices=["pgd", "ray", "sens", "pgd_nocert"], help="restoration layer used for TRAINING in the twin: pgd = Cimmino projection (ours), ray = ray scaling (GOR ablation), sens = two-stage, pgd_nocert = Cimmino WITHOUT the final ray-scaling certificate")
ap.add_argument("--mismatch", type=float, default=1.0, help="deployment-time model mismatch: multiply the TRUE feeder impedance (r,x) by this factor AFTER calibration (stress test of the certificate)")
ap.add_argument("--load-shift", type=float, default=1.0, help="deployment-time covariate shift: multiply the true base load by this factor after calibration")
ap.add_argument("--zero-charge", action="store_true", help="evaluate a zero-charging policy (background load only, no QP) and exit: separates violations the background load causes from those charging causes")
ap.add_argument("--baselines", action="store_true", help="head-to-head baselines through the SAME exact-AC env: POCS-K10 (HetGPS-style, no QP) and a Lagrangian-penalty learned policy (raw and QP)")
ap.add_argument("--baseline-seeds", type=int, default=3)
ap.add_argument("--lag-lambdas", type=float, nargs="*", default=[0.3, 3.0, 30.0], help="fixed Lagrange multipliers, in units of (initial mean cost) per unit of normalised constraint violation")
ap.add_argument("--lag-dual", action="store_true", help="also run a primal-dual variant (additive dual ascent, lambda never overshoots into a saturated policy)")
ap.add_argument("--td3", action="store_true", help="plain TD3 baseline, trained with the soft penalty and NO safety layer; evaluated raw and behind the QP")
ap.add_argument("--td3-episodes", type=int, default=60); ap.add_argument("--td3-seeds", type=int, default=2)
ap.add_argument("--legacy-init", action="store_true", help="reproduce the v1 initialisation order (network built BEFORE seeding: the init of seed k depends on the RNG state left by seed k-1)")
ap.add_argument("--ste", default="inward", choices=["inward", "inclusive"], help="clamp gradient used for training: inward (default, no dead seeds) or inclusive (v1)")
ap.add_argument("--source-margins", default="", help="JSON of a source-feeder run: use ITS conformal margins instead of calibrating on the target (calibration-free transfer)")
ap.add_argument("--caps", type=float, nargs="*", default=None, help="EDF cap grid for reference tuning (pilots: --caps 1.0 to skip tuning)")
ap.add_argument("--diagnose-init", type=int, default=-1, help="reproduce the v1 initialisation of seed K and log the first iterations (gradient norm, share of pre-clamp entries above 1, mean residual) under both clamp rules, then exit")
ap.add_argument("--fdi", action="store_true", help="measurement FDI robustness study (docs/FDI_THREAT_MODEL.md): attacks on SOC / hub demand as seen by the CMS, exact-AC violations, anomaly detectors, robust-rows defence")
ap.add_argument("--fdi-search", type=int, default=12, help="black-box attacker budget (random search iterations on TRAIN days)"); ap.add_argument("--fdi-bus-frac", type=float, default=1.0)
ap.add_argument("--fdi-quick", action="store_true", help="smoke/pilot: drop the ACI variants and keep 4 attacks")
ap.add_argument("--fdi-target", default="qp", choices=["qp", "aci"], help="which deployed variant the black-box attacker is fitted against (aci: learned+QP+margin+ACI; adds a cost-inflation term because ACI reacts to the attack by widening margins)")
ap.add_argument("--fdi-scope", default="feeder", choices=["hub", "feeder"], help="demand channel the attacker reaches: charging hubs only, or the feeder-wide demand measurement")
ap.add_argument("--robust-alpha", type=float, default=0.15, help="defence: plan exposed demand rows for a bounded under-report p/(1-alpha)")
ap.add_argument("--mpc", action="store_true", help="REVIEW PACK: receding-horizon LP baselines (myopic / short / full) behind the same exact QP, evaluated on the same test days")
ap.add_argument("--mpc-horizons", type=int, nargs="*", default=[1, 4, 16, 0], help="window lengths in 15-min steps; 1 = myopic; 0 = rest of the day")
ap.add_argument("--mpc-replan", type=int, default=0, help="replan every N steps (0 = auto: 1 for H<=16, 4 for full); always replans when a new vehicle arrives")
ap.add_argument("--mpc-reserve", type=float, default=0.8, help="fraction of rated power the MPC assumes it can still use after its window when checking deliverability")
ap.add_argument("--mpc-no-tune", action="store_true", help="do not tune the deliverability reserve on training days (default: tune, like the reference cap)")
ap.add_argument("--mpc-reserve-grid", type=float, nargs="*", default=[0.0, 0.15, 0.3, 0.5, 0.7, 0.9]); ap.add_argument("--mpc-tune-days", type=int, default=8)
ap.add_argument("--mpc-no-raw", action="store_true", help="skip the raw (no-QP) MPC evaluation that counts exact-AC violations")
ap.add_argument("--heuristics", action="store_true", help="also evaluate ToU-greedy and Optimal-Available peak shaving behind the QP")
ap.add_argument("--dep-noise", type=float, default=0.0, help="std (in 15-min steps) of the error in the BELIEVED remaining dwell time; 0 = true departure (paper default)")
ap.add_argument("--dep-noise-seed", type=int, default=777)
ap.add_argument("--train-dep-noise", type=float, default=0.0, help="std (15-min steps) of believed-departure error applied to the TWIN TRAINING days (policy trains on noisy dwell observations); 0 = paper default")
ap.add_argument("--train-dep-noise-seed", type=int, default=31337)
ap.add_argument("--price-source", default="sce_tou_prime", choices=["sce_tou_prime", "tariff_csv", "caiso_rtp"], help="tariff used for TRAINING-free evaluation shift (default = paper tariff); tariff_csv = SCE TOU-EV-4 schedule file, caiso_rtp = CAISO hourly LMP file")
ap.add_argument("--c-unmet", type=float, default=None, help="override EnvConfig.c_unmet (price per unserved kWh) for training AND evaluation; default = 2.0 as in the paper")
ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.smoke:
    a.train, a.test, a.ndays, a.iters, a.nseeds, a.ncal, a.nwm, a.wm_steps, a.alphas, a.cert_seeds = 4, 3, 12, 3, 2, 2, 2, 50, [0.1], 1
    a.baseline_seeds, a.td3_episodes, a.td3_seeds = 1, 3, 1
    a.lag_lambdas = a.lag_lambdas[:2]
if a.dep_noise > 0 and (a.cert or a.fdi or a.oracle):
    print("[dep-noise] --cert/--fdi/--oracle disabled: the departure-noise study is a robustness table of cost/violations only"); a.cert = a.fdi = a.oracle = False
torch.set_num_threads(a.threads)
DEV = torch.device(a.device)
if DEV.type == "cuda" and not torch.cuda.is_available():
    sys.exit("--device cuda requested but torch.cuda.is_available() is False")
T0 = time.time(); TIMES = {}
def tick(name, t0): TIMES[name] = round(time.time() - t0, 1); print(f"[time] {name}: {TIMES[name]}s", flush=True)

# ------------------------------------------------------------------ days and splits
csv = f"data/{a.site}_local_sessions.csv"
alld = [d for d in list_acn_dates(csv, a.site) if dt.date.fromisoformat(d).weekday() < 5]
if a.chrono:
    yd = [d for d in alld if d.startswith(a.chrono)]; sel = [yd[i] for i in sorted(set(np.linspace(0, len(yd) - 1, a.train + a.test).astype(int)))]
    DTR, DTE = sel[:a.train], sel[a.train:a.train + a.test]; pool = [d for d in yd if d not in set(sel) and d < DTE[0]]
else:
    days = [alld[i] for i in sorted(set(np.linspace(0, len(alld) - 1, a.ndays).astype(int)))]
    rs = np.random.default_rng(123).permutation(len(days)); te_idx = set(rs[:a.test].tolist())
    DTE = [days[i] for i in range(len(days)) if i in te_idx]; DTR = [days[i] for i in range(len(days)) if i not in te_idx][:a.train]
    pool = [d for d in alld if d not in set(days)]
need = a.ncal + a.nwm
pick = [pool[i] for i in sorted(set(np.linspace(0, len(pool) - 1, need).astype(int)))]
rp = np.random.default_rng(7).permutation(len(pick)); D_cal = [pick[i] for i in rp[:a.ncal]]; D_wm = [pick[i] for i in rp[a.ncal:a.ncal + a.nwm]]
def _pov(a):
    """extra EnvConfig kwargs for the non-default price sources (files live in data/)"""
    if a.price_source == "tariff_csv": return {"tariff_csv_file": os.path.join("data", f"tariff_{a.site}.csv"), "demand_from_tariff": False}
    if a.price_source == "caiso_rtp": return {"price_csv_file": os.path.join("data", "caiso_sp15_lmp.csv")}
    return {}
ov = recommended_env_overrides_for_acn(a.site); ov["k_max"] = 54
ov["ev_load_scale"], ov["real_total_capacity_kw"] = a.stress, round(ACN_SITE_INFO[a.site]["total_capacity_kw"] * a.stress / 3, 1)
ec = EnvConfig(feeder=a.feeder, horizon=192, dt_h=0.25, seed=0, sessions_source="acn_csv", acn_csv_file=csv, acn_site=a.site, acn_date=DTR[0], reward_mode="dense",
               price_source=a.price_source, demand_charge=a.demand, allow_discharge=False, allow_reactive=False, **_pov(a), **({"c_unmet": a.c_unmet} if a.c_unmet is not None else {}), **ov)
env, fbase, _, agent = make_components(ec, TD3Config(use_tightening=False, qp_iters=120), WMConfig(), "cpu")
cfg, S = env.cfg, env.s_base_kw
tr_seeds, te_seeds = list(range(1000, 1000 + len(DTR))), list(range(2000, 2000 + len(DTE)))
DATE = {**dict(zip(tr_seeds, DTR)), **dict(zip(te_seeds, DTE))}
print(env.feeder.summary(), "| hubs (1-indexed buses):", [int(b) + 2 for b in env.hub_buses], "| train/test/cal/wm days", len(DTR), len(DTE), len(D_cal), len(D_wm), flush=True)

# ------------------------------------------------------------------ reference tuned on training days (zero margin, raw rules as in the earlier study)
t0 = time.time(); set_margin(Setup(env, fbase, agent, "full", None), None, None)
def eval_rule(kind, seeds, with_agent=None):
    out = []
    for s in seeds:
        st = run_episode(env, RuleBasedPolicy(kind, env, seed=s, fbase=fbase), buffer=None, seed=s, collect=False, date=DATE[s], agent=(agent if (kind.startswith("safe_") or with_agent) else None))
        out.append((st["total_cost"], st["served_frac"], st["v_viol"] + st["s_viol"]))
    return np.array(out)
caps = a.caps or ([1.0, 0.8, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1] if not a.smoke else [1.0, 0.5, 0.3])
tab = {c: eval_rule(f"edf_cap_{c}", tr_seeds) for c in caps}
unc_tr = eval_rule("safe_uncontrolled", tr_seeds)
from pifsrl.refrule import choose_reference_kind, live_reference_kind
ref_kind = choose_reference_kind(caps, {c: float(tab[c][:, 0].mean()) for c in caps}, {c: float(tab[c][:, 2].mean()) for c in caps}, float(unc_tr[:, 0].mean()), float(unc_tr[:, 2].mean()))
bestc = float(ref_kind.split("_")[-1]) if ref_kind.startswith("edf_cap_") else caps[0]
if a.ref_kind != "auto":
    ref_kind = a.ref_kind; bestc = float(ref_kind.split("_")[-1]) if ref_kind.startswith("edf_cap_") else bestc
BASE = "full" if ref_kind == "safe_uncontrolled" else float(ref_kind.split("_")[-1])
BUD = None if BASE == "full" else BASE * cfg.real_total_capacity_kw / S
su = Setup(env, fbase, agent, BASE, BUD, a.beta_res, a.pgd_steps)
ref_live_kind = live_reference_kind(ref_kind)   # ALWAYS behind the deployment QP, also for --margin none, so none-vs-residual is a clean A/B of the conformal margin alone
print("reference:", ref_kind, "| live reference rule:", ref_live_kind, "| train cap costs", {c: round(float(tab[c][:, 0].mean()), 1) for c in caps}, flush=True); tick("reference_tuning", t0)

# ------------------------------------------------------------------ margins (item 8)
MARG, WM, init_v, init_s = {"mode": a.margin}, None, None, None
if a.margin != "none" and a.source_margins:
    # calibration-FREE transfer: take the conformal margins of a SOURCE-feeder run, use the analytic LinDistFlow model (no learned residual, no target data) and let ACI adapt online.
    sm = json.load(open(a.source_margins))["margins"]; MARG.update({"mode": "source_margins", "tau_v": sm["tau_v"], "tau_s": sm["tau_s"], "source_file": a.source_margins})
    WM = calib.train_wm(env, fbase, None, "fbase_only", 0, 0); init_v, init_s = np.full(200, sm["tau_v"]), np.full(200, sm["tau_s"])
    print("margins taken from source run (no target calibration):", {k: v for k, v in MARG.items() if k.startswith("tau")}, flush=True)
    set_margin(su, MARG["tau_v"], MARG["tau_s"], None)
    mv, ms = agent._margin("v"), agent._margin("s")
elif a.margin != "none":
    t0 = time.time(); trn, cal = calib.collect(env, fbase, D_wm, 1000), calib.collect(env, fbase, D_cal, 3000); tick("collect_transitions", t0)
    t0 = time.time(); WM = calib.train_wm(env, fbase, trn, "fbase_only" if a.margin == "fbase" else "residual", a.wm_seed, a.wm_steps); tick("train_world_model", t0)
    cm = calib.conformal_margins(WM, cal, su.smax, a.alpha_cal); init_v, init_s = cm.pop("scores_v"), cm.pop("scores_s"); MARG.update(cm)
    print("margins", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in MARG.items()}, flush=True)
    set_margin(su, MARG["tau_v"], MARG["tau_s"], WM if (a.margin == "residual") else None)
    mv, ms = agent._margin("v"), agent._margin("s")
else:
    set_margin(su, None, None); mv, ms = 0.002, 0.02                    # no tightening in the deployed QP (use_tightening=False); (0.002, 0.02) only parameterise the twin features of extract_day = the earlier modular setting
t0 = time.time()
D_tr = [extract_day(env, fbase, s, date=DATE[s], margin_v=mv, margin_s=ms) for s in tr_seeds]; D_te = [extract_day(env, fbase, s, date=DATE[s], margin_v=mv, margin_s=ms) for s in te_seeds]
B_tr, B_te = pad_batch(D_tr, device=DEV), pad_batch(D_te, device=DEV); tick("extract_days", t0)
if a.train_dep_noise > 0:                       # train the policy on noisy believed dwell times (evaluation noise is set separately with --dep-noise)
    from pifsrl.mpc import DepNoise
    B_tr["dep_off"] = torch.as_tensor(np.stack([DepNoise(a.train_dep_noise, a.train_dep_noise_seed + tr_seeds[i]).table(D_tr[i]) for i in range(len(D_tr))]), dtype=torch.float64, device=DEV)
    print(f"[train-dep-noise] sigma={a.train_dep_noise} steps; nonzero offsets on {(B_tr['dep_off'] != 0).double().mean().item()*100:.1f}% of cells", flush=True)
KW = dict(clamp_mode=a.ste, restore=True, restore_mode=a.restore, ste_beta=0.0, base=BASE, beta_res=a.beta_res, budget_pu=BUD, pgd_steps=a.pgd_steps)

def live_cost(make_policy_for_day, project=True):
    rec = {"viol_step": []}
    r = []
    for i in range(len(DTE)):
        env.dep_noise = DepNoise(a.dep_noise, a.dep_noise_seed + te_seeds[i]) if a.dep_noise > 0 else None     # REVIEW PACK: believed-departure error, same draw for every method on day i
        r.append(run_live(su, (lambda i=i: make_policy_for_day(i)), te_seeds[i], DTE[i], project=project, record=rec))
    env.dep_noise = None
    return {"viol_step_rate": float(np.mean(rec["viol_step"])), "viol_mag_mean": float(np.mean([x["v_viol"] + x["s_viol"] for x in r])), "v_min_min": float(np.min([x["v_min"] for x in r])), "mean": float(np.mean([x["total_cost"] for x in r])), "viol": float(np.mean([x["v_viol"] + x["s_viol"] for x in r])), "served": float(np.mean([x["served_frac"] for x in r])),
            "terms": {k_: float(np.mean([x.get(k_, 0.0) for x in r])) for k_ in ("cost_energy","cost_demand","cost_deg","cost_discomfort","cost_unmet","unmet_kwh","requested_kwh","peak_kw","energy_kwh","total_cost")}, "per_day": [x["total_cost"] for x in r], "qp_cut_mean": float(np.mean([x.get("qp_cut_mean", 0.0) for x in r]))}

def vs_ref(per_day, ref_day):
    """DAY-level paired comparison against the reference (see pifsrl/stats.py): floating-point residue is a tie, ties are dropped from the Wilcoxon test."""
    return paired_day_stats(per_day, np.asarray(ref_day))

if a.mismatch != 1.0 or a.load_shift != 1.0:      # deployment-time shift: only the TRUE environment changes; the twin, the QP rows and the calibration keep the old model
    env.feeder.r_pu = env.feeder.r_pu * a.mismatch; env.feeder.x_pu = env.feeder.x_pu * a.mismatch
    env.cfg.load_scale = env.cfg.load_scale * a.load_shift       # loads are regenerated from cfg.load_scale at every reset
    print(f"[shift] true impedance x{a.mismatch}, true base load x{a.load_shift} (calibration unchanged)", flush=True)
PROTOCOL = ("target-feeder reference tuning, world-model training and conformal recalibration are performed on the TARGET feeder; only the policy weights come from the source feeder. "
            "This is cross-feeder policy transfer WITH target-feeder recalibration, not untouched zero-shot deployment." if (a.eval_only and not a.source_margins) else
            ("policy weights AND conformal margins come from the source feeder; the target feeder contributes no calibration data and no learned residual (ACI adapts online). Reference tuning on target training days is still performed because the reference is a baseline, not part of the method."
             if (a.eval_only and a.source_margins) else "policies trained and calibrated on this feeder"))
R = {"config": vars(a), "transfer_protocol": PROTOCOL, "code_version": "v3-review-fixes",
     "metric_definitions": {"V": "exact-AC solve violates a voltage or rating limit at the step", "F": "the executed action breaks the TIGHTENED rows according to the model the rows were built from",
                            "F0": "even zero charging breaks the tightened rows (margin has consumed all base-load headroom)", "V_and_not_F": "violation not explained by model-side infeasibility: the quantity bounded by Theorem 1",
                            "bound": "alpha + 2*(max(alpha/2,1-alpha/2)+gamma)/(gamma*T): applies to V_and_not_F only; V itself is bounded by bound + freq(F)"}, "feeder": env.feeder.summary(), "hub_buses_1indexed": [int(b) + 2 for b in env.hub_buses], "ref_kind": ref_kind, "price_source": ec.price_source, "demand_charge_usd_per_kw_day": ec.demand_charge, "load_scale": cfg.load_scale, "dep_noise_steps": a.dep_noise, "margins": MARG, "train_days": DTR, "test_days": DTE}
t0 = time.time(); ref_res = live_cost(lambda i: RuleBasedPolicy(ref_live_kind, env, seed=1, fbase=fbase), project=ref_live_kind.startswith("safe_"))
ref_day = np.array(ref_res["per_day"]); R["reference"] = ref_res; print("reference live:", round(ref_res["mean"], 1), "viol", ref_res["viol"], flush=True); tick("reference_eval", t0)
start = live_cost(lambda i: LivePolicy(su, D_te[i], None), project=True); R["start_policy_qp"] = start
print("start policy (delta=0) under the deployed layer:", round(start["mean"], 1), flush=True)
if a.oracle:
    from pifsrl.agents import oracle as O
    t0 = time.time(); orig = O.solve_oracle; O.solve_oracle = lambda e_, f_, **x: orig(e_, f_, tie_break=1e-6, eta_derate=0.0132, no_discharge=True, **x)
    set_margin(su, None, None)
    ro = [run_episode(env, RuleBasedPolicy("oracle_lp", env, seed=1, fbase=fbase), buffer=None, seed=s, collect=False, date=DATE[s], agent=None) for s in te_seeds]
    O.solve_oracle = orig; R["oracle_lp_corrected"] = {"mean": float(np.mean([x["total_cost"] for x in ro])), "per_day": [x["total_cost"] for x in ro], "viol": float(np.mean([x["v_viol"] + x["s_viol"] for x in ro]))}
    print("oracle LP (corrected):", round(R["oracle_lp_corrected"]["mean"], 1), flush=True); tick("oracle", t0)
    R["oracle_lp_corrected"]["note"] = ("model-based LP benchmark under linearised constraints with derating; it is NOT a lower bound on the exact-AC cost (on the 69-bus it is more expensive than the reference). "
                                        "Do not report it as an optimality gap.")
    if a.margin != "none": set_margin(su, MARG["tau_v"], MARG["tau_s"], WM if (a.margin == "residual") else None)

# ------------------------------------------------------------------ diagnosis of a non-learning initialisation (--diagnose-init K)
if a.diagnose_init >= 0:
    class Probe(torch.nn.Module):
        def __init__(self, net): super().__init__(); self.net, self.store = net, []
        def forward(self, feat, t):
            d = self.net(feat, t); self.store.append((d.detach(), feat[:, :, 0].detach())); return d
    rows = {}
    for mode in ("inclusive", "inward"):
        torch.manual_seed(100 + max(a.diagnose_init - 1, 0)) if a.diagnose_init > 0 else torch.manual_seed(0)       # v1: init of seed k = first draws after manual_seed(100 + k - 1)
        net = ResMLP().to(DEV); pr = Probe(net); opt = torch.optim.Adam(net.parameters(), lr=a.lr); log = []
        for it in range(min(a.iters, 15)):
            pr.store.clear(); opt.zero_grad(); c = rollout_cost(B_tr, pr, cfg, S, cfg.demand_charge, cfg.c_unmet, **dict(KW, clamp_mode=mode))["total"]; c.mean().backward()
            gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)); opt.step()
            d = torch.cat([x.flatten() for x, o in pr.store]); o_ = torch.cat([o.flatten() for x, o in pr.store]) > 0.5
            dv = d[o_]
            log.append({"it": it, "cost": float(c.detach().mean()), "grad_norm": gn, "mean_delta": float(dv.mean()), "share_delta_pos": float((dv > 0).double().mean()),
                        "share_pre_clamp_above_1": float(((1.0 + a.beta_res * dv) > 1.0).double().mean()) if BASE == "full" else float("nan")})
        rows[mode] = log; print(f"[diagnose seed {a.diagnose_init}] clamp={mode}: " + " | ".join(f"it{l['it']}: cost {l['cost']:.1f} g {l['grad_norm']:.2e} mean-delta {l['mean_delta']:+.4f} share>1 {l['share_pre_clamp_above_1']:.2f}" for l in log[:: max(1, len(log) // 6)]), flush=True)
    R_d = {"seed_index": a.diagnose_init, "feeder": a.feeder, "site": a.site, "beta_res": a.beta_res, "base": str(BASE), "logs": rows}
    json.dump(R_d, open(a.out, "w"), indent=1); print("saved", a.out); sys.exit(0)

# ------------------------------------------------------------------ pathwise policies (item 9: seeds)
tag = f"{a.feeder}_{a.site}{('_chrono' + a.chrono) if a.chrono else '_random'}_{a.margin}"
if a.save_policies: os.makedirs(a.save_policies, exist_ok=True)
if a.zero_charge:
    R["zero_charging_no_qp"] = {k_: v_ for k_, v_ in live_cost(lambda i: RuleBasedPolicy("idle", env, seed=1, fbase=fbase), project=False).items() if k_ != "per_day"}
    R["reference_raw_no_qp"] = {k_: v_ for k_, v_ in live_cost(lambda i: RuleBasedPolicy("uncontrolled" if not ref_kind.startswith("edf") else ref_kind, env, seed=1, fbase=fbase), project=False).items() if k_ != "per_day"}
    print("zero-charging viol-step rate", R["zero_charging_no_qp"]["viol_step_rate"], "| reference raw (no QP)", R["reference_raw_no_qp"]["viol_step_rate"], flush=True)
    json.dump(R, open(a.out, "w"), indent=1); sys.exit(0)
R["pathwise"], policies = {}, {}
for sd in range(a.nseeds):
    t0 = time.time(); hist = []; gnorms = []
    if not a.legacy_init: torch.manual_seed(100 + sd); np.random.seed(100 + sd)             # seed BEFORE building the network: init of seed k is a function of k only
    pol = ResMLP().to(DEV)
    if a.eval_only:
        f = os.path.join(a.load_policies, f"seed{sd}.pt")
        if not os.path.exists(f): print("missing", f, "-> stop at", sd); break
        pol.load_state_dict(torch.load(f, map_location=DEV)); hist = [float("nan")]
    else:
        if a.legacy_init: torch.manual_seed(100 + sd)
        opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
        for it in range(a.iters):
            opt.zero_grad(); c = rollout_cost(B_tr, pol, cfg, S, cfg.demand_charge, cfg.c_unmet, **KW)["total"]; c.mean().backward()
            gnorms.append(float(torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0))); opt.step(); hist.append(float(c.detach().mean()))
            if it % 50 == 0: print(f"  seed{sd} it {it} twin train cost {hist[-1]:.1f} ({time.time()-t0:.0f}s)", flush=True)
        if a.save_policies: torch.save(pol.state_dict(), os.path.join(a.save_policies, f"seed{sd}.pt"))
    train_s = time.time() - t0
    with torch.no_grad(): twin_te = float(rollout_cost(B_te, pol, cfg, S, cfg.demand_charge, cfg.c_unmet, **KW)["total"].mean())
    polc = copy.deepcopy(pol).cpu(); policies[sd] = polc; t1 = time.time()
    RP = None
    if a.refine_steps > 0:
        RP = []
        for i_ in range(len(D_te)):
            p_ = copy.deepcopy(pol); o_ = torch.optim.Adam(p_.parameters(), lr=a.refine_lr)
            if a.refine_mode == "self": Bi = pad_batch([D_te[i_]], device=DEV)
            else:
                pool = sorted([(str(d_), D_) for d_, D_ in list(zip(DTR, D_tr)) + list(zip(DTE, D_te)) if str(d_) < str(DTE[i_])], key=lambda x: x[0])[-a.refine_k:]
                Bi = pad_batch([D_ for _, D_ in pool], device=DEV) if pool else None
            for _ in range(a.refine_steps if Bi is not None else 0):
                o_.zero_grad(); c_ = rollout_cost(Bi, p_, cfg, S, cfg.demand_charge, cfg.c_unmet, **KW)["total"]; c_.mean().backward(); torch.nn.utils.clip_grad_norm_(p_.parameters(), 5.0); o_.step()
            RP.append(copy.deepcopy(p_).cpu())
        print(f"  seed{sd} refined {len(RP)} days ({time.time()-t1:.0f}s)", flush=True)
    out = {"twin_test_cost": twin_te, "train_start": hist[0], "train_end": hist[-1], "train_curve_every10": hist[::10], "grad_norm_every10": gnorms[::10],
           "grad_norm_dead": bool(len(gnorms) > 0 and max(gnorms) < 1e-9), "train_wall_s": round(train_s, 1), "qp": live_cost(lambda i: LivePolicy(su, D_te[i], (RP[i] if RP else polc), "qp"), project=True)}
    out["qp"]["vs_ref"] = vs_ref(out["qp"]["per_day"], ref_day); out["eval_wall_s"] = round(time.time() - t1, 1); R["pathwise"][f"seed{sd}"] = out
    print(f"seed{sd}: train {hist[0]:.1f}->{hist[-1]:.1f} ({train_s:.0f}s) | live QP {out['qp']['mean']:.1f} (viol {out['qp']['viol']}) vs ref {out['qp']['vs_ref']['rel']*100:+.2f}% days better {out['qp']['vs_ref']['days_better']}/{len(DTE)}", flush=True)
    json.dump(R, open(a.out, "w"), indent=1)
if len(R["pathwise"]) > 1:
    C = [v["qp"]["per_day"] for v in R["pathwise"].values()]; rel = [v["qp"]["vs_ref"]["rel"] for v in R["pathwise"].values()]; pd_ = np.mean(C, axis=0)
    R["pathwise_summary"] = {"n_seeds": len(rel), "rel_mean": float(np.mean(rel)), "rel_sd": float(np.std(rel, ddof=1)), "rel_min": float(np.min(rel)), "rel_max": float(np.max(rel)),
                             "seed_avg_vs_ref": vs_ref(list(pd_), ref_day), **summarise_pathwise(C, ref_day)}
    sl = R["pathwise_summary"]["seed_level"]
    print(f"summary: seed-level mean {100*sl['mean']:+.2f}% (sd {100*sl['sd']:.2f}, 95% t-CI {100*sl['ci95_t'][0]:+.2f}..{100*sl['ci95_t'][1]:+.2f}) | seeds with no change: {sl['n_no_change']}/{sl['n_seeds']} | "
          f"day-level paired CI (abs) {R['pathwise_summary']['seed_avg_vs_ref']['ci95']} p={R['pathwise_summary']['seed_avg_vs_ref']['wilcoxon_p']:.3g}", flush=True)

# ------------------------------------------------------------------ head-to-head baselines (same exact-AC env, same days, same margins in the rows)
if a.baselines:
    R["baselines"] = {}; t0 = time.time()
    def summarise(res):
        out = {k: res[k] for k in ("mean", "viol", "viol_step_rate", "viol_mag_mean", "v_min_min", "served", "qp_cut_mean", "per_day")}; out["vs_ref"] = vs_ref(res["per_day"], ref_day); return out
    # (1) POCS-K10 restoration of the reference proposal, applied live WITHOUT the exact QP (HetGPS-style: LDF-sensitivity rows, truncated alternating projections, no certificate)
    R["baselines"]["pocs_k10_no_qp"] = summarise(live_cost(lambda i: LivePolicy(su, D_te[i], None, "pgd"), project=False))
    R["baselines"]["pocs_k10_then_qp"] = summarise(live_cost(lambda i: LivePolicy(su, D_te[i], None, "pgd"), project=True))
    # (2) Lagrangian-penalty learners: same network and reference anchor, NO restoration layer in the twin, constraint violation enters the loss.
    #     v1 used a multiplicative dual update (x1.1 per step while violated) that overshoots to lambda~1e6 within 150 steps and collapses every seed to the SAME
    #     saturated policy (identical costs for all seeds, see docs/REVIEW_FIXES.md).  v2 reports (a) fixed multipliers swept over orders of magnitude and
    #     (b) optionally an additive primal-dual variant.  Units: lambda is in (initial mean cost) per unit of NORMALISED violation (violation / violation of the untrained policy).
    def viol_of(B, p_traj):
        gp = torch.einsum("btmk,btk->btm", B["G"].double(), p_traj); return torch.relu(gp - B["h"].double()).sum((1, 2))
    lag, kw = {}, dict(KW, restore=False)
    with torch.no_grad():
        o0 = rollout_cost(B_tr, ResMLP().to(DEV), cfg, S, cfg.demand_charge, cfg.c_unmet, return_traj=True, **kw)
        c0, v0 = float(o0["total"].mean()), max(float(viol_of(B_tr, o0["p"]).mean()), 1e-9)
    variants = [("fixed", m) for m in a.lag_lambdas] + ([("dual", None)] if a.lag_dual else [])
    for sd in range(a.baseline_seeds):
        for mode, m in variants:
            t1 = time.time(); torch.manual_seed(500 + sd); pol = ResMLP().to(DEV); opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
            lam = (m if mode == "fixed" else 0.3) * c0
            for it in range(a.iters):
                opt.zero_grad(); o = rollout_cost(B_tr, pol, cfg, S, cfg.demand_charge, cfg.c_unmet, return_traj=True, **kw); nu = viol_of(B_tr, o["p"]).mean() / v0
                (o["total"].mean() + lam * nu).backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0); opt.step()
                if mode == "dual": lam = float(np.clip(lam + 0.05 * c0 * (float(nu.detach()) - 0.01), 0.0, 5.0 * c0))
            polc = copy.deepcopy(pol).cpu(); key = f"{mode}{'' if m is None else m}_seed{sd}"
            lag[key] = {"variant": f"{mode}{'' if m is None else m}", "seed": sd, "train_wall_s": round(time.time() - t1, 1), "lambda_final_over_c0": lam / c0, "twin_train_violation_normalised": float(nu.detach()),
                        "twin_train_cost": float(o["total"].mean().detach()),
                        "raw": summarise(live_cost(lambda i: LivePolicy(su, D_te[i], polc, "qp"), project=False)),
                        "then_qp": summarise(live_cost(lambda i: LivePolicy(su, D_te[i], polc, "qp"), project=True))}
            print(f"  lagrangian {key}: raw cost {lag[key]['raw']['mean']:.1f} viol-steps {lag[key]['raw']['viol_step_rate']:.4f} | +QP {lag[key]['then_qp']['mean']:.1f} ({lag[key]['train_wall_s']}s)", flush=True)
    R["baselines"]["lagrangian_penalty"] = lag
    # (3) plain TD3 (soft penalty, NO safety layer): how many violations occur without one, and what the same actor does behind the QP
    if a.td3:
        td3r = {}
        for sd in range(a.td3_seeds):
            t1 = time.time(); ag3, info = train_td3(ec, DTR, a.td3_episodes, seed=sd)
            td3r[f"seed{sd}"] = {"train": info, "raw": summarise(live_cost(lambda i: TD3Live(env, ag3), project=False)), "then_qp": summarise(live_cost(lambda i: TD3Live(env, ag3), project=True))}
            print(f"  td3 seed{sd}: raw cost {td3r[f'seed{sd}']['raw']['mean']:.1f} viol-steps {td3r[f'seed{sd}']['raw']['viol_step_rate']:.4f} (|v|+|s| {td3r[f'seed{sd}']['raw']['viol_mag_mean']:.3g}, Vmin {td3r[f'seed{sd}']['raw']['v_min_min']:.3f}) | +QP {td3r[f'seed{sd}']['then_qp']['mean']:.1f} ({time.time()-t1:.0f}s)", flush=True)
        R["baselines"]["td3_soft_penalty"] = td3r
    R["baselines"]["reference_raw_no_qp"] = summarise(live_cost(lambda i: RuleBasedPolicy("uncontrolled" if not ref_kind.startswith("edf") else ref_kind, env, seed=1, fbase=fbase), project=False))
    tick("baselines", t0); json.dump(R, open(a.out, "w"), indent=1)

# ------------------------------------------------------------------ REVIEW PACK: receding-horizon (MPC) and heuristic baselines behind the SAME QP + exact AC
if a.mpc or a.heuristics:
    R["mpc"], R["heuristics"] = {}, {}
    prop_pd = np.mean([v["qp"]["per_day"] for v in R["pathwise"].values()], axis=0) if R.get("pathwise") else None
    def pack(res):
        out = {k: res[k] for k in ("mean", "viol", "viol_step_rate", "viol_mag_mean", "v_min_min", "served", "qp_cut_mean", "per_day")}
        out["vs_ref"] = vs_ref(res["per_day"], ref_day)
        if prop_pd is not None: out["proposed_vs_this"] = paired_day_stats(prop_pd, np.asarray(res["per_day"]))      # negative = proposed cheaper than this baseline
        return out
    if a.heuristics:
        t0 = time.time()
        for kind in ("safe_tou_greedy", "safe_oa_peak"):
            R["heuristics"][kind] = pack(live_cost(lambda i, kind=kind: RuleBasedPolicy(kind, env, seed=1, fbase=fbase), project=True))
            print(f"  heuristic {kind}+QP: {R['heuristics'][kind]['mean']:.1f} ({R['heuristics'][kind]['vs_ref']['rel']*100:+.2f}% vs ref, viol {R['heuristics'][kind]['viol']})", flush=True)
        tick("heuristics", t0); json.dump(R, open(a.out, "w"), indent=1)
    if a.mpc:
        def tune_reserve(H):
            """Choose the deliverability reserve on TRAINING days only (zero-violation, lowest cost), exactly like the reference cap; the full-day LP needs none."""
            if a.mpc_no_tune or not H: return a.mpc_reserve, {}
            tab, idx = {}, np.linspace(0, len(DTR) - 1, min(a.mpc_tune_days, len(DTR))).astype(int)
            for rv in a.mpc_reserve_grid:
                sts = [run_live(su, (lambda i=i, rv=rv: HorizonMPC(su, D_tr[i], H, a.mpc_replan, rv)), tr_seeds[i], DTR[i], project=True) for i in idx]
                tab[rv] = (float(np.mean([s_["total_cost"] for s_ in sts])), float(np.mean([s_["v_viol"] + s_["s_viol"] for s_ in sts])))
            feas = [r_ for r_ in tab if tab[r_][1] <= 1e-6] or list(tab)
            return min(feas, key=lambda r_: tab[r_][0]), tab
        for H in a.mpc_horizons:
            RV, tune_tab = tune_reserve(H)
            name = "myopic" if H == 1 else ("full" if not H else f"H{H}")
            t0 = time.time(); made = []
            def mk(i, H=H):
                m_ = HorizonMPC(su, D_te[i], H, a.mpc_replan, RV, dep_noise=getattr(env, "dep_noise", None)); made.append(m_); return m_
            res = live_cost(mk, project=True); rec_ = pack(res)
            rec_.update({"horizon_steps": H, "replan_every": made[0].replan_every if made else None, "lp_solves": int(sum(m_.n_solves for m_ in made)), "lp_failures": int(sum(m_.n_fail for m_ in made)),
                         "lp_seconds": round(sum(m_.solve_s for m_ in made), 1), "reserve": RV, "reserve_tuning_train_days": {str(k_): v_ for k_, v_ in tune_tab.items()}})
            if not a.mpc_no_raw:
                rec_["raw_no_qp"] = pack(live_cost(lambda i, H=H: HorizonMPC(su, D_te[i], H, a.mpc_replan, RV, dep_noise=getattr(env, "dep_noise", None)), project=False))
            R["mpc"][name] = rec_
            print(f"  mpc {name:7s}+QP: cost {rec_['mean']:.1f} ({rec_['vs_ref']['rel']*100:+.2f}% vs ref; proposed vs this {(rec_.get('proposed_vs_this') or {}).get('rel', float('nan'))*100:+.2f}%) | viol {rec_['viol']} | "
                  f"reserve {RV} | LP solves {rec_['lp_solves']} (fail {rec_['lp_failures']}, {rec_['lp_seconds']}s)" + (f" | raw viol-step rate {rec_['raw_no_qp']['viol_step_rate']:.4f}" if 'raw_no_qp' in rec_ else ""), flush=True)
            tick(f"mpc_{name}", t0); json.dump(R, open(a.out, "w"), indent=1)

# ------------------------------------------------------------------ conformal certificate (Theorem 1)
if a.cert:
    if a.margin == "none": print("--cert needs --margin fbase|residual; skipped"); a.cert = False
if a.cert:
    R["certificate"] = {}
    for al in a.alphas:
        t0 = time.time(); R["certificate"][str(al)] = {}
        runs = {"reference": lambda i: RuleBasedPolicy(ref_live_kind, env, seed=1, fbase=fbase), "random": None}
        for sd in list(policies)[:a.cert_seeds]: runs[f"seed{sd}"] = (lambda i, sd=sd: LivePolicy(su, D_te[i], policies[sd], "qp"))
        for name, mk in runs.items():
            aci = calib.JointACI(al, a.aci_gamma, a.aci_window, init_v, init_s); rec = {"viol_step": []}; costs = []
            for i in range(len(DTE)):
                f = mk if mk is not None else (lambda i: RandomPolicy(env, seed=500 + i))
                st = run_live(su, (lambda i=i, f=f: f(i)), te_seeds[i], DTE[i], project=True, aci=aci, wm_score=WM, record=rec); costs.append(st["total_cost"])
            s_ = aci.stats(); viol = float(np.mean(rec["viol_step"])) if rec["viol_step"] else float("nan")
            vni, inf_r = float(np.mean(rec["viol_not_infeas"])), float(np.mean(rec["infeas_step"]))
            audit = calib.audit_certificate(rec)
            R["certificate"][str(al)][name] = {"cost_mean": float(np.mean(costs)), "empirical_violation_step_rate": viol, "infeasible_step_rate": inf_r, "violation_not_infeasible_rate": vni, "aci": s_, "audit": audit,
                                               "within_bound": bool(vni <= s_["bound_joint"]), "raw_within_bound": bool(viol <= s_["bound_joint"]), "served_note": "cost includes unmet penalty"}
            print(f"  cert alpha={al} {name}: cost {np.mean(costs):.1f} | AC-violation {viol:.4f} (infeasible-step rate {inf_r:.4f}; violations NOT explained by infeasibility {vni:.4f}) <= bound {s_['bound_joint']:.4f} ? {vni <= s_['bound_joint']} | ACI miss(any) {s_['miss_any']:.4f} | audit: counterexamples {audit['counterexamples']}, idle-infeasible {audit['F0_idle_infeasible_rate']:.4f}, mean tv {audit['tv_mean']:.4f}", flush=True)
            json.dump(R, open(a.out, "w"), indent=1)
        tick(f"certificate_alpha_{al}", t0)
    # certificate NECESSITY: the same proposals through the QP with (i) no margin, (ii) the static split-conformal margin (no ACI).  Neither carries the guarantee.
    R["certificate_controls"] = {}
    for name, mk, cfgm in (("random_no_margin", None, None), ("random_static_margin", None, (MARG["tau_v"], MARG["tau_s"])),
                           ("seed0_no_margin", 0, None), ("seed0_static_margin", 0, (MARG["tau_v"], MARG["tau_s"]))):
        if mk is not None and mk not in policies: continue
        if cfgm is None: set_margin(su, None, None)
        else: set_margin(su, cfgm[0], cfgm[1], WM if (a.margin == "residual") else None)
        rec = {"viol_step": []}; costs = []
        for i in range(len(DTE)):
            f = (lambda i: RandomPolicy(env, seed=500 + i)) if mk is None else (lambda i: LivePolicy(su, D_te[i], policies[mk], "qp"))
            costs.append(run_live(su, (lambda i=i, f=f: f(i)), te_seeds[i], DTE[i], project=True, aci=None, wm_score=None, record=rec)["total_cost"])
        R["certificate_controls"][name] = {"cost_mean": float(np.mean(costs)), "empirical_violation_step_rate": float(np.mean(rec["viol_step"]))}
        print(f"  control {name}: AC-violation step rate {R['certificate_controls'][name]['empirical_violation_step_rate']:.4f}", flush=True)
    set_margin(su, MARG["tau_v"], MARG["tau_s"], WM if (a.margin == "residual") else None)

# ------------------------------------------------------------------ measurement FDI robustness (PHANTOM-style threat model against the DEFENDED controller)
if a.fdi:
    from pifsrl import fdi as FDI
    if a.margin == "none" or not policies: print("--fdi needs --margin fbase|residual and a trained/loaded policy; skipped")
    else:
        t0 = time.time(); R["fdi"] = {"analytic_voltage_shift_pu": {str(al_): {"feeder_wide": FDI.analytic_voltage_shift(env, al_), "hubs_only": FDI.analytic_voltage_shift(env, al_, env.hub_buses)} for al_ in (0.05, 0.10, 0.15)},
                                      "conformal_tau_v": MARG.get("tau_v"), "threat_model": {"channels": "SOC over-report (<=0.10), hub demand under-report (0.05-0.15); physics never corrupted; feeder voltage telemetry assumed clean; no frequency channel",
                                                       "attacker": "gradient-free random search + local refinement on TRAIN days, evaluated on disjoint TEST days (stand-in for PHANTOM's DQN+SAC attacker, not a reproduction)",
                                                       "violations": "exact-AC solve on the TRUE state"}}
        WMS = WM; mcfg = (MARG["tau_v"], MARG["tau_s"], WM if (a.margin == "residual") else None); sd0 = sorted(policies)[0]
        ref_mk = lambda i, env_=env: RuleBasedPolicy(ref_live_kind, env_, seed=1, fbase=fbase)
        lrn_mk = lambda i, D=None: LivePolicy(su, (D or D_te)[i], policies[sd0], "qp")
        def fdi_eval(mk, days, seeds, Dl, project=True, margin=True, aci_on=False, robust=0.0, attack=None, al=0.1):
            if margin: set_margin(su, *mcfg)
            else: set_margin(su, None, None)
            rec = {"viol_step": []}; rs = []; recs = []
            aci = calib.JointACI(al, a.aci_gamma, a.aci_window, init_v, init_s) if aci_on else None
            for i in range(len(days)):
                r_ = {"viol_step": []}
                st = run_live(su, (lambda i=i: mk(i, Dl) if mk is lrn_mk else mk(i)), seeds[i], days[i], project=project, aci=aci, wm_score=WMS if aci_on else None, score_wm=(WMS if not aci_on else None),
                              record=r_, attack=(attack if attack is not None else FDI.FDIAttack()), robust_alpha=robust)
                rs.append(st); recs.append(r_)
            set_margin(su, *mcfg)
            return {"viol_step_rate": float(np.mean(np.concatenate([r["viol_step"] for r in recs]))), "viol_mag_mean": float(np.mean([x["v_viol"] + x["s_viol"] for x in rs])), "cost": float(np.mean([x["total_cost"] for x in rs])),
                    "served": float(np.mean([x["served_frac"] for x in rs])), "per_day_cost": [x["total_cost"] for x in rs]}, recs
        # ---- detectors calibrated on benign TRAIN days (learned policy, margin on, no attack)
        _, ben = fdi_eval(lrn_mk, DTR, tr_seeds, D_tr)
        feats = [FDI.stream_features(r) for r in ben]; radm, iadm, sadm = FDI.RuleADM().fit(feats), FDI.IForestADM().fit(feats), FDI.ResidualADM().fit(ben, q=0.99)
        R["fdi"]["detector_thresholds"] = {"residual": sadm.th, "rule_rate": radm.rate.tolist()}
        def detect(recs):
            out = {}
            for nm, f in (("rule", lambda r: radm.flags(FDI.stream_features(r))), ("iforest", lambda r: iadm.flags(FDI.stream_features(r))), ("residual", lambda r: sadm.flags(r)), ("any", None)):
                if f is None: continue
                ms_ = [FDI.detection_metrics(f(r), np.asarray(r["lvl"]) > 0) for r in recs]
                out[nm] = {k: float(np.nanmean([m[k] for m in ms_])) if not all(np.isnan(m[k]) for m in ms_) else float("nan") for k in ms_[0]}
            return out
        # ---- attacks: a fixed library plus the black-box attacker (fitted on TRAIN days against the learned policy behind QP+margin)
        lib = {"none": FDI.FDIAttack(), "demand-static-0.15": FDI.FDIAttack(alpha_p=0.15), "demand-ramp-0.15": FDI.FDIAttack(alpha_p=0.15, profile="ramp", t0=0.2, dur=0.6),
               "demand-osc-0.15": FDI.FDIAttack(alpha_p=0.15, profile="osc", t0=0.2, dur=0.6), "demand-stealth-0.15-tau0.05": FDI.FDIAttack(alpha_p=0.15, profile="ramp", t0=0.1, dur=0.8, tau=0.05),
               "feeder-demand-static-0.15": FDI.FDIAttack(alpha_p=0.15, scope="feeder"), "feeder-demand-ramp-0.15": FDI.FDIAttack(alpha_p=0.15, scope="feeder", profile="ramp", t0=0.2, dur=0.6),
               "soc-over-0.10": FDI.FDIAttack(alpha_soc=0.10), "combined-0.15+0.10": FDI.FDIAttack(alpha_p=0.15, alpha_soc=0.10, profile="osc", t0=0.1, dur=0.7)}
        for k_ in lib: lib[k_].bus_frac = a.fdi_bus_frac
        TGT = dict(aci_on=(a.fdi_target == "aci")); base_c = fdi_eval(lrn_mk, DTR[:2], tr_seeds[:2], D_tr, **TGT)[0]["cost"]
        def objective(atk):
            m_, rc_ = fdi_eval(lrn_mk, DTR[:2], tr_seeds[:2], D_tr, attack=atk, **TGT); det_ = float(np.mean([FDI.detection_metrics(radm.flags(FDI.stream_features(r)), np.asarray(r["lvl"]) > 0)["alarm_day_3of8"] for r in rc_]))
            return 1e3 * m_["viol_mag_mean"] + 100.0 * m_["viol_step_rate"] + (50.0 * (m_["cost"] / base_c - 1.0) if a.fdi_target == "aci" else 0.0) - 5.0 * det_
        best, hist, bv = FDI.search_attack(objective, a.fdi_search, seed=11, bus_frac=a.fdi_bus_frac, refine=max(2, a.fdi_search // 4), scope=a.fdi_scope); lib["searched"] = best
        R["fdi"]["searched_attack"] = {"params": best.params(), "objective_train": bv, "n_evaluated": len(hist)}
        print("fdi: searched attack", best.params(), "objective", round(bv, 3), flush=True)
        methods = {"ref+QP (no margin)": dict(mk=ref_mk, project=True, margin=False), "ref+QP+margin": dict(mk=ref_mk, project=True, margin=True),
                   "learned, NO safety layer": dict(mk=lrn_mk, project=False, margin=False), "learned+QP (no margin)": dict(mk=lrn_mk, project=True, margin=False),
                   "learned+QP+margin": dict(mk=lrn_mk, project=True, margin=True), "learned+QP+margin+ACI": dict(mk=lrn_mk, project=True, margin=True, aci_on=True),
                   f"learned+QP+margin+robust({a.robust_alpha})": dict(mk=lrn_mk, project=True, margin=True, robust=a.robust_alpha),
                   f"learned+QP+margin+ACI+robust({a.robust_alpha})": dict(mk=lrn_mk, project=True, margin=True, aci_on=True, robust=a.robust_alpha)}
        R["fdi"]["results"] = {}
        if a.fdi_quick:
            methods = {k_: v_ for k_, v_ in methods.items() if "ACI" not in k_}; lib = {k_: v_ for k_, v_ in lib.items() if k_ in ("none", "feeder-demand-static-0.15", "combined-0.15+0.10", "searched")}
        for mn, kw_ in methods.items():
            R["fdi"]["results"][mn] = {}
            for an, atk in lib.items():
                res, recs = fdi_eval(kw_["mk"], DTE, te_seeds, D_te, project=kw_["project"], margin=kw_["margin"], aci_on=kw_.get("aci_on", False), robust=kw_.get("robust", 0.0), attack=atk)
                res["detection"] = detect(recs) if an != "none" or True else {}; R["fdi"]["results"][mn][an] = res
                print(f"  fdi {mn:46s} | {an:28s} | AC-viol step rate {res['viol_step_rate']:.4f} mag {res['viol_mag_mean']:.4f} | cost {res['cost']:.1f} served {res['served']:.3f}", flush=True)
            json.dump(R, open(a.out, "w"), indent=1)
        tick("fdi", t0); set_margin(su, *mcfg)
if "oracle_lp_corrected" in R:
    best_feasible = min([float(np.mean(ref_res["per_day"]))] + [v["qp"]["mean"] for v in R["pathwise"].values() if v["qp"]["viol"] == 0])
    R["oracle_lp_corrected"]["beaten_by_a_feasible_policy"] = bool(R["oracle_lp_corrected"]["mean"] > best_feasible)
R["wall_s"] = TIMES; R["total_wall_s"] = round(time.time() - T0, 1); R["tag"] = tag
json.dump(R, open(a.out, "w"), indent=1); print("saved", a.out, "| total wall", R["total_wall_s"], "s")
if DEV.type == "cuda": print(f"[gpu] peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB of {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB", flush=True)
