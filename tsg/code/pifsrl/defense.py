"""Trusted-source ESTIMATION defence for the telemetry channels attacked in pifsrl.fdi (DSN revision, experiment X3).

Idea.  The detect-then-tighten response (fail-safe hold with a larger robust bound) denies service for as long as an attack persists.  When a trusted
source for the attacked quantity exists, the controller can instead ESTIMATE the true quantity and plan on the estimate, so that the attack changes neither
the rows nor the policy input (up to estimation error), and no blanket tightening is needed.  Two channels, two trusted sources:

  SoC     trusted source: metered per-session charging energy (the executed power the EVSE delivers, which the controller commands and a revenue meter
          confirms) and the session's capacity / nominal efficiency (known at plug-in).  Estimate: dead-reckoning
              s_hat_k(t) = min(1, s_hat_k(t-1) + eta_ch * p_exec_k(t-1) * dt / cap_pu_h_k)         (same session)
          anchored at the FIRST reported SoC of the session.  Reported increments after the anchor are IGNORED, so a multiplicative over-report no longer
          grows with the SoC.  An attacker can still bias the anchor; `anchor="oracle"` shows the upper bound when an independent initial SoC exists.
          `eta_model='nominal'` (default, what the controller's own SoC model assumes) or 'curve' (vehicle efficiency curve known).
  demand  trusted source: aggregate exogenous demand at the feeder head (head-end power minus metered EV power minus losses), relative noise `demand_sigma`.
          Estimate of the under-report fraction from the PREVIOUS step: a_obs = 1 - sum(reported_prev)/sum(trusted_prev); EWMA a_hat; the controller then
          plans on reported / (1 - a_hat) on every bus (uniform correction: exact for feeder-wide attacks, conservative for hub-only attacks).

The wrapper implements the FDIAttack interface used by pifsrl.e2e.run_live (reset, bind, measure, mask_scores, active), so it drops into W.run(attack=...).
`measure` returns CORRECTED values; the raw reported-vs-estimated gaps are logged per step (`episodes[i]['a_hat'|'soc_gap']`) for alert-only monitoring.
Not covered: attacks that also falsify the trusted source (see the paper's threat model) and bus-resolved demand attacks (needs bus-level trusted meters).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .fdi import FDIAttack


class DefendedChannel:
    def __init__(self, attack: Optional[FDIAttack] = None, soc: bool = True, demand: bool = True, anchor: str = "reported",
                 demand_sigma: float = 0.0, ewma: float = 0.5, a_cap: float = 0.5, seed: int = 0, eta_model: str = "nominal", forge_kappa: float = 0.0,
                 reference: str = "oracle", head_sigma: float = 0.0, ev_sigma: float = 0.0, loss_frac: Optional[float] = None):
        assert anchor in ("reported", "oracle") and eta_model in ("nominal", "curve")
        self.eta_model = eta_model
        assert reference in ("oracle", "reconstructed")
        # reference="oracle": the simulator's aggregate exogenous load (idealised, as in the first sweep).
        # reference="reconstructed": what a feeder-head meter allows:  D_ref = sum(A p_ev) + losses - p_slack, from the slack (head) reading with relative noise
        #   head_sigma, the metered EV power with relative noise ev_sigma, and losses = loss_frac * slack reading (None -> the true losses, i.e. exact reconstruction).
        self.reference, self.head_sigma, self.ev_sigma, self.loss_frac = reference, float(head_sigma), float(ev_sigma), loss_frac
        self.loss_ratio: list = []                                   # true loss / slack per step (benign calibration of loss_frac)
        self.kappa = float(forge_kappa)      # fraction of the demand forgery that ALSO reaches the aggregate-load reference (0 = unforged, 1 = reference carries the same forgery)
        self.inner = attack if attack is not None else FDIAttack()
        self.do_soc, self.do_demand, self.anchor = soc, demand, anchor
        self.sigma, self.lam, self.a_cap, self.seed = float(demand_sigma), float(ewma), float(a_cap), int(seed)
        self.episodes: list = []
        self._cache: dict = {}
        self._env = None
        self._last_evsum = 0.0

    # --------------------------------------------------------------- FDIAttack interface
    @property
    def active(self) -> bool:
        return True

    def mask_scores(self, t, sv, ss):
        return self.inner.mask_scores(t, sv, ss)

    def reset(self):
        self.inner.reset()
        self._cache = {}
        self._s_hat = None; self._ids = None; self._a_hat = 0.0
        self._last_p = None; self._prev_sums = None; self._last_info = None
        self.episodes.append({"a_hat": [], "soc_gap": []})

    def bind(self, env):
        self.inner.bind(env)
        self._env = env
        self._install_hook(env)
        return self

    # --------------------------------------------------------------- executed-power hook (metered energy)
    def _install_hook(self, env):
        cur = env.step
        if getattr(cur, "_defense_hook", False):
            cur._target = self
            return
        orig = cur

        def hooked(a_phys, *args, **kw):
            tgt = hooked._target
            if tgt is not None:
                a = np.asarray(a_phys, dtype=np.float64)
                lo, hi = env.action_bounds()
                p_ev, _ = env.split_action(np.clip(a, lo, hi))
                tgt._last_p = np.where(env.occupied, p_ev, 0.0)
                tgt._last_evsum = float(np.sum(env.A @ tgt._last_p))
            res = orig(a_phys, *args, **kw)
            if tgt is not None:
                info = res[-1] if isinstance(res, tuple) else None
                if info is not None and hasattr(info, "p_grid"):
                    tgt._last_info = (float(info.p_grid), float(info.losses), tgt._last_evsum)
                    if abs(info.p_grid) > 1e-12:
                        tgt.loss_ratio.append(float(info.losses) / float(info.p_grid))
            return res

        hooked._defense_hook, hooked._target, hooked._orig = True, self, orig
        env.step = hooked

    @staticmethod
    def uninstall(env):
        cur = env.step
        if getattr(cur, "_defense_hook", False):
            env.step = cur._orig

    # --------------------------------------------------------------- the corrected measurement
    def measure(self, t, soc, p_exo, q_exo):
        if t in self._cache:
            return self._cache[t]
        env = self._env
        s_att, p_att, q_att, lvl = self.inner.measure(t, soc, p_exo, q_exo)
        s_out, p_out, q_out = s_att.copy(), p_att.copy(), q_att.copy()
        gap = 0.0
        if self.do_soc:
            ids = np.array([id(x) if x is not None else 0 for x in env.slot_sess])
            occ = env.occupied > 0.5
            _, cap, _, _ = env._slot_arrays()
            cap_pu_h = np.maximum(cap, 1e-6) / env.s_base_kw
            if self._s_hat is None:
                self._s_hat = np.zeros_like(s_att)
            new = occ.copy() if self._ids is None else (occ & (ids != self._ids))     # new session in the slot -> anchor again
            cont = occ & ~new
            adv = np.zeros_like(s_att)
            if self._last_p is not None:
                eta = env.cfg.eta_ch if self.eta_model == "nominal" else (env.cfg.eta_ch - env.cfg.eta_curv * (self._s_hat - 0.5) ** 2)   # 'curve': vehicle efficiency curve known
                adv = eta * self._last_p * env.cfg.dt_h / cap_pu_h
            est = self._s_hat.copy()
            est[cont] = np.clip(self._s_hat[cont] + adv[cont], 0.0, 1.0)
            est[new] = (np.asarray(soc, float)[new] if self.anchor == "oracle" else s_att[new])
            est[~occ] = 0.0
            self._s_hat, self._ids = est, ids
            if occ.any():
                gap = float(np.max(np.abs(s_att[occ] - est[occ])))
            s_out = np.where(occ, est, s_att)
        a_obs = 0.0
        if self.do_demand:
            tt = min(t, env.cfg.horizon - 1)
            if t >= 1:
                tp = t - 1
                rng = np.random.default_rng([self.seed, int(t)])
                if self.reference == "oracle" or self._last_info is None:
                    trusted_prev = float(np.sum(env.p_exo[tp])) * (1.0 + self.sigma * rng.standard_normal())
                else:
                    p_grid, loss_true, ev_sum = self._last_info
                    p_head = p_grid * (1.0 + self.head_sigma * rng.standard_normal())                  # head-meter (slack) reading
                    ev_meas = ev_sum * (1.0 + self.ev_sigma * rng.standard_normal())                     # metered charging power
                    loss_est = loss_true if self.loss_frac is None else self.loss_frac * p_head
                    trusted_prev = ev_meas + loss_est - p_head                                          # = sum of exogenous injections (negative = load)
                rep_prev = self._prev_sums
                if rep_prev is not None and self.kappa > 0.0:
                    trusted_prev = (1.0 - self.kappa) * trusted_prev + self.kappa * rep_prev      # reference forged by a fraction kappa of the injected error
                if rep_prev is not None and abs(trusted_prev) > 1e-9:          # loads are stored as NEGATIVE injections: use the ratio, not the sign
                    a_obs = float(np.clip(1.0 - rep_prev / trusted_prev, -self.a_cap, self.a_cap))
                    self._a_hat = float(np.clip((1 - self.lam) * self._a_hat + self.lam * a_obs, 0.0, self.a_cap))
            self._prev_sums = float(np.sum(p_att))
            f = 1.0 / max(1.0 - self._a_hat, 1e-3)
            p_out, q_out = p_att * f, q_att * f
        self.episodes[-1]["a_hat"].append(self._a_hat); self.episodes[-1]["soc_gap"].append(gap)
        self._cache[t] = (s_out, p_out, q_out, lvl)
        return self._cache[t]
