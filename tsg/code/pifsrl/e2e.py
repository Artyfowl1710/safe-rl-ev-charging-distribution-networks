"""End-to-end pathwise experiment machinery: residual policy trained in the differentiable twin with the SAME calibrated margins
that the deployed safety layer uses, evaluated live under the exact QP and the exact AC solve, optionally with an online ACI
certificate.  Functions here are used by scripts/e2e_pathwise.py (and by tests/test_e2e_smoke.py).
"""
from __future__ import annotations

import numpy as np
import torch

from .diffenv import pad_batch, project_pgd, base_fraction
from .agents.trainer import run_episode, _make_ctx
from .calib import step_scores


class ResMLP(torch.nn.Module):
    """delta = tanh(net(x)); last layer zero-initialised, so the policy STARTS AT the reference rule."""

    def __init__(self, d=10, h=48):
        super().__init__()
        self.n = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.Tanh(), torch.nn.Linear(h, h), torch.nn.Tanh(), torch.nn.Linear(h, 1)).double()
        torch.nn.init.zeros_(self.n[-1].weight)
        torch.nn.init.zeros_(self.n[-1].bias)

    def forward(self, feat, t):
        return torch.tanh(self.n(feat).squeeze(-1))


class Setup:
    """Everything the live policy needs from the experiment (replaces the module-level globals of the older scripts)."""

    def __init__(self, env, fbase, agent, base, budget_pu, beta_res=0.5, pgd_steps=10):
        self.env, self.fbase, self.agent = env, fbase, agent
        self.cfg, self.S = env.cfg, env.s_base_kw
        self.base, self.budget_pu, self.beta_res, self.pgd_steps = base, budget_pu, beta_res, pgd_steps
        self.smax = fbase.s_max.float().cpu()


class LivePolicy:
    """Residual policy evaluated inside V2GEnv.  mode 'qp' returns the raw proposal (the exact QP projects it); 'pgd' applies the twin's restoration."""

    def __init__(self, su: Setup, day, pol, mode="qp"):
        self.su, self.b, self.pol, self.mode = su, pad_batch([day]), pol, mode
        self.site_prev = 0.0
        self.peak = 0.0
        self.last = None
        b = self.b
        dn = getattr(su.env, "dep_noise", None)                     # REVIEW PACK: believed departure error (observation only)
        self.off = torch.as_tensor(dn.table(day), dtype=torch.float64).unsqueeze(0) if (dn is not None and dn.sigma > 0) else None
        self.capn = float(b["rate"].sum(2).max(1).values.clamp_min(1e-9))
        self.price = b["price"]
        self.pmaxn = float(self.price.max())
        self.prank = (self.price.unsqueeze(2) >= self.price.unsqueeze(1)).double().mean(2)

    def __call__(self):
        su, env, cfg, S = self.su, self.su.env, self.su.cfg, self.su.S
        b, t = self.b, env.t
        K = b["K"]
        if self.last is not None:
            self.site_prev = float(self.last[:K].sum())
            self.peak = max(self.peak, self.site_prev)
        soc = torch.as_tensor(env.soc[:K], dtype=torch.float64).unsqueeze(0)
        occ = b["occ"][:, t]
        cap_pu_h = b["cap_kwh"][:, t].clamp_min(1e-6) / S
        head = (cfg.soc_max - soc).clamp_min(0) * cap_pu_h / (cfg.eta_ch * cfg.dt_h)
        pmax = torch.minimum(b["rate"][:, t], head) * occ
        same = (b["sid"][:, t:, :] == b["sid"][:, t:t + 1, :]) & (b["occ"][:, t:, :] > .5)
        tl = torch.cumprod(same.double(), 1).sum(1)
        if self.off is not None:
            tl = torch.where(occ > 0.5, (tl + self.off[:, t]).clamp_min(1.0), tl)
        need = (b["tgt"][:, t] - soc).clamp_min(0) * cap_pu_h / cfg.eta_ch
        t_left = (tl * cfg.dt_h).clamp_min(cfg.dt_h)
        T = b["T"]
        feat = torch.stack([occ, (self.price[:, t] / self.pmaxn).unsqueeze(1).expand(1, K), self.prank[:, t].unsqueeze(1).expand(1, K), soc,
                            (b["tgt"][:, t] - soc).clamp_min(0), tl / T,
                            (need / (b["rate"][:, t].clamp_min(1e-9) * t_left)).clamp(0, 2) * occ, b["rate"][:, t] / b["rate"].max().clamp_min(1e-9),
                            torch.full((1, K), self.site_prev / self.capn, dtype=torch.float64), torch.full((1, K), self.peak / self.capn, dtype=torch.float64)], 2)
        with torch.no_grad():
            delta = self.pol(feat, t) if self.pol is not None else torch.zeros(1, K, dtype=torch.float64)
            u = (base_fraction(su.base, pmax, need, tl, occ, su.budget_pu) + su.beta_res * delta).clamp(0, 1)
            p = u * pmax
            if self.mode == "pgd":
                p, _ = project_pgd(p, b["G"][:, t].double(), b["h"][:, t].double(), torch.zeros_like(pmax), pmax, n_steps=su.pgd_steps)
        return p[0].numpy()


class RandomPolicy:
    """Adversarial/untrained proposal: uniform in the action box.  Used to show that the certificate does not depend on the policy."""

    def __init__(self, env, seed=0):
        self.env, self.rng = env, np.random.default_rng(seed)

    def __call__(self):
        lo, hi = self.env.action_bounds()
        return lo + self.rng.random(len(lo)) * (hi - lo)


def set_margin(su: Setup, tv, ts, wm=None):
    """Configure the deployed safety layer with scalar voltage margin tv and rating-normalised thermal margin ts.  tv is None -> no tightening."""
    ag = su.agent
    ag.cfg.use_tightening = tv is not None
    ag.wm = su.projection_model_cuda if wm is not None and wm is getattr(su, "projection_model_cpu", None) else wm
    if tv is not None:
        ag.tighten.margin_v, ag.tighten.margin_v_vec = float(tv), None
        ag.tighten.margin_s_vec = (float(ts) * su.smax).numpy()
        ag.tighten.margin_s = float(ts * su.smax.max())


def run_live(su: Setup, make_policy, seed, date, project=True, aci=None, wm_score=None, record=None, attack=None, robust_alpha=0.0, score_wm=None, failsafe=None, margin_floor=None, margin_ratchet=None, trace=False):
    """One live day.  If `aci` (a JointACI) is given, the safety layer's margins are refreshed from it before every projection and the
    conformal scores of the executed action are fed back after it (wm_score: the world model whose predictions the rows were built from).
    `record` (dict of lists) collects per-step violation indicators.
    attack (pifsrl.fdi.FDIAttack, possibly inactive): the CMS-side measurements (SOC, hub demand) are corrupted; the physics is not.  The safety-layer rows, the
    policy's SOC feature and the conformal scores see the corrupted values; `record` also receives the measured streams for the anomaly detectors.
    robust_alpha: plan the exposed demand rows for a bounded under-report (p_plan = p_meas / (1 - robust_alpha)).  score_wm: world model used to record
    the conformal scores (sv, ss) when no ACI object is present (margins are then NOT adapted).
    failsafe: {"th": {"sv","ss","r_soc"} benign-q99 thresholds, "alpha": extra robust alpha applied while active, "hold": steps, "k": 3, "w": 8} -- online response: when
    >= k of the last w steps are flagged by the physics-residual detector, the exposed demand rows are planned for an under-report of `alpha` for `hold` steps.
    margin_floor: (fv, fs) lower bound on the ACI margins.
    margin_ratchet: (fv, fs) higher floor activated after the fail-safe alarm. An optional `flag(sv, ss, r_soc)` in
    the fail-safe config replaces its default one-sided alarm. Set alpha=0 to use the alarm without robust rows.
    trace: also retain exact-AC severity, applied row diagnostics, meter intervals and episode settlement."""
    import time as _time
    _t0 = _time.perf_counter()
    env, ag = su.env, su.agent
    from .fdi import AttackedPolicy, attacked_view
    pol = make_policy()
    if attack is not None:
        attack.reset(); attack.bind(env); pol = AttackedPolicy(env, pol, attack)
    _orig_mk = None
    scoring = aci is not None or score_wm is not None
    wm_s = wm_score if aci is not None else score_wm
    _orig_step, _orig_sa, _orig_polytope = env.step, ag.safe_action, ag.make_polytope
    state = {"last": None, "fs_until": -1, "fs_hist": []}
    env._fs_rob = 0.0
    if failsafe is not None:
        assert scoring, "failsafe needs the conformal scores (pass score_wm or aci)"
    if margin_ratchet is not None and (aci is None or failsafe is None):
        raise ValueError("An alarm-triggered margin ratchet requires ACI and an alarm configuration")
    if trace:
        if record is None:
            raise ValueError("A replay trace requires a record dictionary")
        record["steps"] = []
        record["date"], record["seed"] = date, seed
        session_ids = {}

    def record_polytope(*a, **k):
        poly = _orig_polytope(*a, **k)
        state["polytope"] = poly
        return poly

    def live_margins():
        tv, ts = aci.margins()
        if margin_floor is not None:
            tv, ts = max(tv, margin_floor[0]), max(ts, margin_floor[1])
        if margin_ratchet is not None and env.t <= state["fs_until"]:
            tv, ts = max(tv, margin_ratchet[0]), max(ts, margin_ratchet[1])
        return tv, ts

    def safe_action(*a, **k):
        if aci is not None:
            tv, ts = live_margins()
            set_margin(su, tv, ts, wm_score if (wm_score is not None and wm_score.net is not None) else None)
        return _orig_sa(*a, **k)

    def step(act, **kw):
        act_np = np.asarray(act, dtype=np.float64).copy()
        if hasattr(pol, "last"):
            pol.last = act_np
        t = env.t
        tt_ = min(t, env.cfg.horizon - 1)
        soc_v, p_v, q_v = env.soc.copy(), env.p_exo[tt_].copy(), env.q_exo[tt_].copy()
        lvl = 0.0
        if attack is not None:
            soc_v, p_v, q_v, lvl = attack.measure(t, soc_v, p_v, q_v)          # what the CMS believes at this step
        if scoring:
            ctx, meta, _ = _make_ctx(env)
            if aci is not None:
                tv_, ts_ = live_margins()
                sv, ss, infeas, infeas_idle = step_scores(env, wm_s, ctx, meta, act_np.astype(np.float32), soc_v, p_v, q_v, env.price[tt_], su.smax, margins=(tv_, ts_), p_exo_true=env.p_exo[tt_].copy(), q_exo_true=env.q_exo[tt_].copy())
            else:
                sv, ss = step_scores(env, wm_s, ctx, meta, act_np.astype(np.float32), soc_v, p_v, q_v, env.price[tt_], su.smax, p_exo_true=env.p_exo[tt_].copy(), q_exo_true=env.q_exo[tt_].copy())
        sv_true, ss_true = (sv, ss) if scoring else (0.0, 0.0)
        if scoring and attack is not None:
            sv, ss = attack.mask_scores(t, sv, ss)                      # what the feedback channel is told
        if trace:
            alarm, rs_ = None, 0.0
            applied_failsafe = env._fs_rob > 0
            effective_robust = robust_alpha + env._fs_rob
            lo, hi = env.action_bounds()
            clipped = np.clip(act_np, lo, hi)
            p_exec = np.where(env.occupied, env.split_action(clipped)[0], 0.0)
            energy = p_exec * env.s_base_kw * env.cfg.dt_h
            session_steps = []
            for i, session in enumerate(env.slot_sess):
                if session is None or not env.occupied[i]:
                    continue
                session_id = session_ids.setdefault(id(session), len(session_ids))
                session_steps.append({
                    "session_id": session_id, "soc_true": float(env.soc[i]),
                    "soc_reported": float(soc_v[i]),
                    "capacity_kwh": float(session.cap_kwh * env.cfg.cluster_size),
                    "delivered_kwh": float(energy[i]),
                    "eta_ch_effective": float(env.cfg.eta_ch - env.cfg.eta_curv * (env.soc[i] - 0.5) ** 2),
                })
            masks = {
                "soc": bool(np.any(soc_v != env.soc)),
                "demand": bool(np.any(p_v != env.p_exo[tt_]) or np.any(q_v != env.q_exo[tt_])),
                "feedback": bool(scoring and (sv != sv_true or ss != ss_true)),
            }
            F = F0 = margin_v = margin_s = thermal_margin = None
            if project:
                poly = state.pop("polytope")
                action = torch.as_tensor(clipped, dtype=poly.G.dtype, device=poly.G.device)
                F = bool(((poly.G[0] @ action - poly.h[0]) > 1e-6).any())
                F0 = bool((poly.h[0] < -1e-6).any())
                margin_v = float(ag.tighten.margin_v) if ag.cfg.use_tightening else 0.0
                margin_s = float(ag.tighten.margin_s / su.smax.max()) if ag.cfg.use_tightening else 0.0
                if ag.cfg.use_tightening:
                    applied = ag._margin("s") / su.smax
                    thermal_margin = [float(applied.min()), float(applied.max())]
                else:
                    thermal_margin = [0.0, 0.0]
        if attack is not None:
            m = env.occupied > 0.5
            ids = np.array([id(x) if x is not None else 0 for x in env.slot_sess])
            record.setdefault("soc_mean", []).append(float(soc_v[m].mean()) if m.any() else 0.0)
            record.setdefault("hub_p", []).append(float(p_v[np.asarray(env.hub_buses, int)].sum()))
            record.setdefault("lvl", []).append(float(lvl))
            prev = state.get("prev")
            meta_ = env.slot_meta()
            rs_ = 0.0
            discrepancy = expected = np.empty(0)
            if prev is not None:
                both = prev["occ"] & m & (prev["ids"] == ids) & (ids != 0)         # same session at t-1 and t (no arrival/departure jump)
                pk = prev["act"][:env.k_max]
                pred = prev["soc"] + env.cfg.eta_ch * pk * env.cfg.dt_h / prev["cap"]
                discrepancy = (soc_v - pred)[both]
                expected = (pred - prev["soc"])[both]
                nz_cfg = failsafe.get("meter_noise") if failsafe is not None else None
                if nz_cfg and discrepancy.size:
                    # reading noise on SoC (difference of two readings) and relative metered-energy error; deterministic given state
                    rng_nz = np.random.default_rng([int(nz_cfg.get("seed", 0)), int(t), int(round(1e6 * float(soc_v.sum()))) % (2**31)])
                    discrepancy = (discrepancy + np.sqrt(2.0) * float(nz_cfg["soc_sigma"]) * rng_nz.standard_normal(discrepancy.size)
                                   + float(nz_cfg["energy_rel"]) * expected * rng_nz.standard_normal(discrepancy.size))
                rs_ = float(np.abs(discrepancy).max()) if discrepancy.size else 0.0
            z_soc = float(discrepancy.sum())
            if record is not None:
                record.setdefault("r_soc", []).append(rs_)
                record.setdefault("z_soc", []).append(z_soc)
                record.setdefault("z_exp", []).append(float(expected.sum()))
                record.setdefault("z_exp2", []).append(float(np.square(expected).sum()))
                record.setdefault("z_n", []).append(int(expected.size))
            if failsafe is not None:
                if margin_ratchet is not None and record is not None:
                    record.setdefault("ratchet_active", []).append(float(t <= state["fs_until"]))
                combined_flag = failsafe.get("combined_flag")
                flag = failsafe.get("flag")
                if combined_flag is not None:
                    fl = bool(combined_flag(sv, ss, rs_, z_soc))
                elif flag is not None:
                    fl = bool(flag(sv, ss, rs_))
                else:
                    th = failsafe["th"]
                    fl = bool(sv > th["sv"] or ss > th["ss"] or rs_ > th["r_soc"])
                if trace:
                    alarm = fl
                state["fs_hist"].append(fl)
                if sum(state["fs_hist"][-failsafe.get("w", 8):]) >= failsafe.get("k", 3):
                    state["fs_until"] = t + failsafe.get("hold", 12)
                env._fs_rob = float(failsafe["alpha"]) if t + 1 <= state["fs_until"] else 0.0
                if record is not None:
                    record.setdefault("fs_active", []).append(float(env._fs_rob > 0))
                    record.setdefault("fs_flag", []).append(fl)
            previous_action = act_np
            if failsafe is not None and failsafe.get("combined_flag") is not None:
                lo, hi = env.action_bounds()
                previous_action = np.clip(act_np, lo, hi)
            state["prev"] = {"soc": soc_v.copy(), "act": previous_action.copy(), "cap": np.maximum(meta_["cap_pu_h"], 1e-6), "occ": m.copy(), "ids": ids}
        out = _orig_step(act, **kw)
        info = out[3]
        if aci is not None:
            aci.update(sv, ss)
        if record is not None:
            viol = float(info.n_v_violations > 0 or info.n_s_violations > 0)
            record["viol_step"].append(viol)
            if scoring and aci is None:
                record.setdefault("sv", []).append(float(sv)); record.setdefault("ss", []).append(float(ss))
                record.setdefault("sv_true", []).append(float(sv_true)); record.setdefault("ss_true", []).append(float(ss_true))
            if aci is not None:
                record.setdefault("infeas_step", []).append(float(infeas))
                record.setdefault("infeas_idle_step", []).append(float(infeas_idle))
                record.setdefault("viol_not_infeas", []).append(float(viol > 0 and not infeas))
                record.setdefault("viol_mag", []).append(float(max(info.v_violation_max, info.s_violation)))
                for k_, v_ in (("sv", sv), ("ss", ss), ("tv", tv_), ("ts", ts_), ("sv_true", sv_true), ("ss_true", ss_true)): record.setdefault(k_, []).append(float(v_))
        if trace:
            record["steps"].append({
                "t": t, "V": bool(viol), "F": F, "F0": F0, "margin_v": margin_v, "margin_s": margin_s,
                "thermal_margin_applied_range": thermal_margin,
                "score_F": bool(infeas) if aci is not None else None,
                "score_F0": bool(infeas_idle) if aci is not None else None,
                "score_rows_match_qp": False,
                "qp_solver_status": None,
                "sv": sv if scoring else None, "ss": ss if scoring else None,
                "sv_true": sv_true if scoring else None, "ss_true": ss_true if scoring else None,
                "r_soc": rs_, "alarm": alarm, "failsafe_active": applied_failsafe,
                "robust_alpha_applied": effective_robust, "attack_level": float(lvl), "attack_masks": masks,
                "voltage_violation_pu": float(info.v_violation_max),
                "branch_overload_pu": float(info.s_violation_max),
                "energy_kwh": float(info.energy_served_kwh), "sessions": session_steps,
            })
        return out

    env.step = step
    if aci is not None:
        ag.safe_action = safe_action
    if trace and project:
        ag.make_polytope = record_polytope
    import pifsrl.agents.trainer as _tr
    _orig_mk = _tr._make_ctx
    if attack is not None or robust_alpha > 0 or failsafe is not None:
        _tr._make_ctx = attacked_view(env, attack, robust_alpha).make_ctx(_orig_mk)
    try:
        st = run_episode(env, pol, buffer=None, seed=seed, collect=False, date=date, agent=(ag if project else None))
    finally:
        env.step = _orig_step
        ag.safe_action = _orig_sa
        if trace and project:
            ag.make_polytope = _orig_polytope
        _tr._make_ctx = _orig_mk
        env._fs_rob = 0.0
    if trace:
        record["billing"] = {key: st[key] for key in (
            "cost_energy", "cost_demand", "cost_deg", "cost_discomfort", "cost_unmet", "total_cost",
            "requested_kwh", "unmet_kwh", "served_frac",
        )}
        record["sessions"] = [{
            "session_id": session_ids[id(session)], "soc_target": float(session.soc_tgt),
            "soc_achieved": soc, "capacity_kwh": float(session.cap_kwh * env.cfg.cluster_size),
            "scheduled_departure_step": session.t_dep,
            "horizon_settlement": bool(session.t_dep > env.cfg.horizon),
        } for session, soc in env.departed]
    st["wall_s"] = _time.perf_counter() - _t0
    return st
