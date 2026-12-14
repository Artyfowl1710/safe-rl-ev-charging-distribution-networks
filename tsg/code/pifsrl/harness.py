"""Shared experimental world for the ACM / security suite (scripts/acm_suite.py).

`build(...)` re-creates exactly the setup of scripts/e2e_pathwise.py (same days, reference tuning, conformal margins, world model, twin training of the residual
policies) and returns a `World` with one evaluation entry point, `World.run(...)`, so every experiment uses identical days, policies, margins and metrics.
Policies are loaded from `load_policies/seed*.pt` when present (the main runner saves them), otherwise trained here.
"""
from __future__ import annotations

import copy
import datetime as dt
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from . import calib
from . import fdi as FDI
from .agents.baselines import RuleBasedPolicy
from .agents.safe_td3 import TD3Config
from .agents.trainer import make_components, run_episode
from .diffenv import extract_day, pad_batch, rollout_cost
from .e2e import LivePolicy, ResMLP, Setup, run_live, set_margin
from .env.sessions import ACN_SITE_INFO, list_acn_dates, recommended_env_overrides_for_acn
from .env.v2g_env import EnvConfig
from .models.world_model import WMConfig


def _log(msg):
    print(msg, flush=True)


class World:
    """Everything an experiment needs.  Attributes are filled by `build`."""

    # ---------------------------------------------------------------- shifts (deployment-time, after calibration)
    def set_shift(self, mismatch=1.0, load_shift=1.0):
        env = self.env
        if not hasattr(self, "_orig"):
            self._orig = (env.feeder.r_pu.copy(), env.feeder.x_pu.copy(), env.cfg.load_scale)
        env.feeder.r_pu, env.feeder.x_pu = self._orig[0] * mismatch, self._orig[1] * mismatch
        env.cfg.load_scale = self._orig[2] * load_shift
        self.shift = (mismatch, load_shift)

    def enable_cuda_projection(self):
        """Move live QP inference to CUDA while preserving the CPU plant and calibration."""
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA projection requires a CUDA-enabled PyTorch runtime")
        self.agent.fbase = copy.deepcopy(self.fbase).to("cuda")
        self.su.projection_model_cpu = self.WM
        self.su.projection_model_cuda = copy.deepcopy(self.WM).to("cuda") if self.WM is not None else None
        self.agent.device = "cuda"
        if self.agent.wm is self.WM:
            self.agent.wm = self.su.projection_model_cuda

    # ---------------------------------------------------------------- policy makers
    def maker(self, kind: str, split: str = "test", seed_idx: int = 0):
        D = self.D_te if split == "test" else self.D_tr
        if kind == "ref":
            return lambda i: RuleBasedPolicy(self.ref_live_kind, self.env, seed=1, fbase=self.fbase)
        if kind == "price-greedy":
            return lambda i: RuleBasedPolicy("tou_greedy", self.env, seed=1, fbase=self.fbase)
        sd = sorted(self.policies)[seed_idx % len(self.policies)]
        return lambda i: LivePolicy(self.su, D[i], self.policies[sd], "qp")

    def days(self, split):
        return (self.DTE, self.te_seeds) if split == "test" else (self.DTR, self.tr_seeds)

    # ---------------------------------------------------------------- the one evaluation entry point
    def run(self, kind="learned", split="test", attack=None, robust=0.0, aci=None, failsafe=None, margin_floor=None, margin=True, project=True,
            score=False, seed_idx=0, ndays=None, aci_alpha=0.1, margin_override=None, margin_ratchet=None, trace=False):
        """Run the chosen controller over the days of `split`.  Returns (summary dict, list of per-day records).
        kind: 'ref' | 'learned';  margin: conformal margin on/off in the rows;  aci: True -> ACI-refreshed margins (alpha=aci_alpha);  project=False -> NO safety layer;
        score=True -> record conformal scores (needed by the residual detector and fail-safe).
        trace=True -> also retain aligned per-step and session-level replay diagnostics."""
        if margin and margin_override is not None:
            set_margin(self.su, margin_override[0], margin_override[1], self.WM if self.margin_mode == "residual" else None)
        elif margin and self.MARG.get("tau_v") is not None:
            set_margin(self.su, self.MARG["tau_v"], self.MARG["tau_s"], self.WM if self.margin_mode == "residual" else None)
        else:
            set_margin(self.su, None, None)
        days, seeds = self.days(split)
        n = len(days) if ndays is None else min(ndays, len(days))
        mk = self.maker(kind, split, seed_idx)
        recs, sts = [], []
        for i in range(n):
            ac = calib.JointACI(aci_alpha, self.aci_gamma, self.aci_window, self.init_v, self.init_s) if aci else None
            r_ = {"viol_step": []}
            st = run_live(self.su, (lambda i=i: mk(i)), seeds[i], days[i], project=project, aci=ac, wm_score=(self.WM if ac is not None else None),
                          score_wm=(self.WM if (score or failsafe is not None) and ac is None else None), record=r_,
                          attack=(attack if attack is not None else FDI.FDIAttack()), robust_alpha=robust, failsafe=failsafe, margin_floor=margin_floor,
                          margin_ratchet=margin_ratchet, trace=trace)
            recs.append(r_); sts.append(st)
        set_margin(self.su, self.MARG["tau_v"], self.MARG["tau_s"], self.WM if self.margin_mode == "residual" else None) if self.MARG.get("tau_v") is not None else set_margin(self.su, None, None)
        vr = np.array([np.mean(r["viol_step"]) for r in recs])
        out = {"viol_step_rate": float(vr.mean()), "viol_mag_mean": float(np.mean([s["v_viol"] + s["s_viol"] for s in sts])), "cost": float(np.mean([s["total_cost"] for s in sts])),
               "served": float(np.mean([s["served_frac"] for s in sts])), "wall_s_per_day": float(np.mean([s["wall_s"] for s in sts])),
               "per_day_cost": [float(s["total_cost"]) for s in sts], "per_day_viol_rate": vr.tolist(), "per_day_viol_mag": [float(s["v_viol"] + s["s_viol"]) for s in sts],
               "per_day_served": [float(s["served_frac"]) for s in sts]}
        return out, recs

    # ---------------------------------------------------------------- detectors on benign TRAIN days
    def fit_detectors(self, lstm_epochs=30, seed_idx=0, q=0.99, trace=False):
        """Detectors are FITTED on the first half of the benign train days and their score distributions are CALIBRATED on the second half (so that thresholds at a
        target false-alarm rate are not optimistically biased by having been fitted on the same days)."""
        _, ben = self.run("learned", "train", margin=True, score=True, seed_idx=seed_idx, trace=trace)
        h = max(1, (len(ben) + 1) // 2); fit_r, cal_r = ben[:h], (ben[h:] or ben[:h])
        feats = [FDI.stream_features(r) for r in fit_r]
        self.det = {"rule": FDI.RuleADM().fit(feats), "iforest": FDI.IForestADM().fit(feats), "residual": FDI.ResidualADM().fit(fit_r, q=q)}
        self.det["lstm"] = FDI.LSTMADM(epochs=lstm_epochs).fit(feats)
        self.ben_train, self.cal_recs = ben, cal_r
        self.cal_scores = self.det_scores(cal_r)
        return self.det

    def combined(self, scores):
        """Percentile-OR combination (PHANTOM's logical OR of its ADM layers): every layer's score is mapped to its percentile among the calibration scores,
        the combination is the max percentile.  'or_phantom' = rule|iforest|lstm;  'or_all' additionally includes our residual detector."""
        def pct(nm):
            """-log empirical tail probability among calibration scores (+ a continuous excess term above the calibration maximum, so that scores beyond it stay ranked)."""
            cal = np.sort(np.concatenate(self.cal_scores[nm])); n = max(len(cal), 1)
            f = lambda x: -np.log((n - np.searchsorted(cal, x, side="left") + 1) / (n + 1.0)) + np.log1p(np.maximum(x / (abs(cal[-1]) + 1e-9) - 1.0, 0.0))
            return [f(x) for x in scores[nm]]
        P = {nm: pct(nm) for nm in ("rule", "iforest", "lstm", "residual")}
        out = dict(scores)
        out["or_phantom"] = [np.max([P[n][i] for n in ("rule", "iforest", "lstm")], axis=0) for i in range(len(scores["rule"]))]
        out["or_all"] = [np.max([P[n][i] for n in ("rule", "iforest", "lstm", "residual")], axis=0) for i in range(len(scores["rule"]))]
        return out

    def det_scores(self, recs):
        """name -> list of per-day score arrays (higher = more anomalous)."""
        out = {"rule": [], "iforest": [], "lstm": [], "residual": [], "residual_sv": [], "residual_ss": [], "residual_soc": []}
        for r in recs:
            F = FDI.stream_features(r)
            out["rule"].append(self.det["rule"].score(F)); out["iforest"].append(self.det["iforest"].score(F)); out["lstm"].append(self.det["lstm"].score(F))
            out["residual"].append(self.det["residual"].score(r))
            for nm, parts in (("residual_sv", ("sv",)), ("residual_ss", ("ss",)), ("residual_soc", ("r_soc",))):
                out[nm].append(self.det["residual"].score(r, parts))
        return out


def build(feeder="ieee33", site="jpl", smoke=False, margin="residual", stress=2.0, train=30, test=20, ndays=50, iters=150, nseeds=3, lr=3e-3, ncal=8, nwm=16, wm_steps=1500,
          wm_seed=0, alpha_cal=0.01, beta_res=1.0, pgd_steps=10, restore="pgd", ste="inward", demand=1.5, caps=None, load_policies="", save_policies="", threads=2,
          aci_gamma=0.05, aci_window=500, device="cpu", chrono="", require_saved_policies=False):
    torch.set_num_threads(threads)
    if smoke:
        train, test, ndays, iters, nseeds, ncal, nwm, wm_steps = 4, 3, 12, 3, min(nseeds, 2), 2, 2, 50
    saved_states = None
    if require_saved_policies:
        if not load_policies or save_policies or nseeds < 1:
            raise ValueError("Evaluation requires saved policy inputs and no policy output directory")
        paths = [os.path.join(load_policies, f"seed{sd}.pt") for sd in range(nseeds)]
        missing = [path for path in paths if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(f"Missing policy checkpoints: {', '.join(missing)}")
        saved_states = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
        with torch.random.fork_rng(devices=[]):
            model = ResMLP()
            for state in saved_states:
                model.load_state_dict(state)
    t00 = time.time()
    csv = f"data/{site}_local_sessions.csv"
    alld = [d for d in list_acn_dates(csv, site) if dt.date.fromisoformat(d).weekday() < 5]
    days = [alld[i] for i in sorted(set(np.linspace(0, len(alld) - 1, ndays).astype(int)))]
    rs = np.random.default_rng(123).permutation(len(days)); te_idx = set(rs[:test].tolist())
    DTE = [days[i] for i in range(len(days)) if i in te_idx]; DTR = [days[i] for i in range(len(days)) if i not in te_idx][:train]
    pool = [d for d in alld if d not in set(days)]
    need = ncal + nwm
    pick = [pool[i] for i in sorted(set(np.linspace(0, len(pool) - 1, need).astype(int)))]
    rp = np.random.default_rng(7).permutation(len(pick)); D_cal = [pick[i] for i in rp[:ncal]]; D_wm = [pick[i] for i in rp[ncal:ncal + nwm]]
    ov = recommended_env_overrides_for_acn(site); ov["k_max"] = 54
    ov["ev_load_scale"], ov["real_total_capacity_kw"] = stress, round(ACN_SITE_INFO[site]["total_capacity_kw"] * stress / 3, 1)
    ec = EnvConfig(feeder=feeder, horizon=192, dt_h=0.25, seed=0, sessions_source="acn_csv", acn_csv_file=csv, acn_site=site, acn_date=DTR[0], reward_mode="dense",
                   price_source="sce_tou_prime", demand_charge=demand, allow_discharge=False, allow_reactive=False, **ov)
    env, fbase, _, agent = make_components(ec, TD3Config(use_tightening=False, qp_iters=120), WMConfig(), "cpu")
    cfg, S = env.cfg, env.s_base_kw
    tr_seeds, te_seeds = list(range(1000, 1000 + len(DTR))), list(range(2000, 2000 + len(DTE)))
    DATE = {**dict(zip(tr_seeds, DTR)), **dict(zip(te_seeds, DTE))}
    # ---- reference tuned on training days
    set_margin(Setup(env, fbase, agent, "full", None), None, None)

    def eval_rule(kind, seeds):
        out = []
        for s in seeds:
            st = run_episode(env, RuleBasedPolicy(kind, env, seed=s, fbase=fbase), buffer=None, seed=s, collect=False, date=DATE[s], agent=(agent if kind.startswith("safe_") else None))
            out.append((st["total_cost"], st["served_frac"], st["v_viol"] + st["s_viol"]))
        return np.array(out)
    caps = caps or ([1.0, 0.8, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1] if not smoke else [1.0, 0.5, 0.3])
    tab = {c: eval_rule(f"edf_cap_{c}", tr_seeds) for c in caps}
    feas = [c for c in caps if tab[c][:, 2].mean() <= 1e-6] or caps; bestc = min(feas, key=lambda c: tab[c][:, 0].mean())
    unc = eval_rule("safe_uncontrolled", tr_seeds)
    ref_kind = "safe_uncontrolled" if (unc[:, 2].mean() <= 1e-6 and unc[:, 0].mean() < tab[bestc][:, 0].mean()) else f"edf_cap_{bestc}"
    BASE = "full" if ref_kind == "safe_uncontrolled" else float(ref_kind.split("_")[-1])
    BUD = None if BASE == "full" else BASE * cfg.real_total_capacity_kw / S
    su = Setup(env, fbase, agent, BASE, BUD, beta_res, pgd_steps)
    ref_live_kind = ref_kind if (margin == "none" or ref_kind.startswith("safe_")) else "safe_" + ref_kind
    # ---- margins
    MARG, WM, init_v, init_s = {"mode": margin}, None, None, None
    if margin != "none":
        trn, cal = calib.collect(env, fbase, D_wm, 1000), calib.collect(env, fbase, D_cal, 3000)
        WM = calib.train_wm(env, fbase, trn, "fbase_only" if margin == "fbase" else "residual", wm_seed, wm_steps)
        cm = calib.conformal_margins(WM, cal, su.smax, alpha_cal); init_v, init_s = cm.pop("scores_v"), cm.pop("scores_s"); MARG.update(cm)
        set_margin(su, MARG["tau_v"], MARG["tau_s"], WM if margin == "residual" else None)
        mv, ms = agent._margin("v"), agent._margin("s")
        self_cal = cal
    else:
        set_margin(su, None, None); mv, ms = 0.002, 0.02; self_cal = None
    D_tr = [extract_day(env, fbase, s, date=DATE[s], margin_v=mv, margin_s=ms) for s in tr_seeds]; D_te = [extract_day(env, fbase, s, date=DATE[s], margin_v=mv, margin_s=ms) for s in te_seeds]
    B_tr = None if require_saved_policies else pad_batch(D_tr, device=device)
    KW = dict(clamp_mode=ste, restore=True, restore_mode=restore, ste_beta=0.0, base=BASE, beta_res=beta_res, budget_pu=BUD, pgd_steps=pgd_steps)
    # ---- policies
    policies = {}
    for sd in range(nseeds):
        torch.manual_seed(100 + sd); np.random.seed(100 + sd)
        pol = ResMLP().to(device)
        f = os.path.join(load_policies, f"seed{sd}.pt") if load_policies else ""
        if saved_states is not None:
            pol.load_state_dict(saved_states[sd])
        elif f and os.path.exists(f):
            pol.load_state_dict(torch.load(f, map_location=device))
        else:
            opt = torch.optim.Adam(pol.parameters(), lr=lr)
            for it in range(iters):
                opt.zero_grad(); c = rollout_cost(B_tr, pol, cfg, S, cfg.demand_charge, cfg.c_unmet, **KW)["total"]; c.mean().backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0); opt.step()
            if save_policies:
                os.makedirs(save_policies, exist_ok=True); torch.save(pol.state_dict(), os.path.join(save_policies, f"seed{sd}.pt"))
        policies[sd] = copy.deepcopy(pol).cpu()
    W = World()
    W.__dict__.update(dict(env=env, fbase=fbase, agent=agent, su=su, cfg=cfg, S=S, DTR=DTR, DTE=DTE, tr_seeds=tr_seeds, te_seeds=te_seeds, D_tr=D_tr, D_te=D_te, D_cal=D_cal, D_wm=D_wm,
                           ref_kind=ref_kind, ref_live_kind=ref_live_kind, MARG=MARG, WM=WM, init_v=init_v, init_s=init_s, policies=policies, margin_mode=margin, cal=self_cal,
                           aci_gamma=aci_gamma, aci_window=aci_window, feeder=feeder, site=site, shift=(1.0, 1.0), beta_res=beta_res, smoke=smoke, stress=stress))
    _log(f"[harness] {feeder}/{site} built in {time.time()-t00:.0f}s | reference {ref_kind} | margins tau_v={MARG.get('tau_v')} tau_s={MARG.get('tau_s')} | {len(policies)} policies | train/test days {len(DTR)}/{len(DTE)}")
    return W


def describe(W: World) -> dict:
    return {"feeder": W.feeder, "site": W.site, "reference": W.ref_kind, "n_train_days": len(W.DTR), "n_test_days": len(W.DTE), "n_policies": len(W.policies), "stress": W.stress,
            "beta_res": W.beta_res, "margins": {k: v for k, v in W.MARG.items() if isinstance(v, (int, float, str))}, "hubs_1indexed": [int(b) + 2 for b in W.env.hub_buses]}
