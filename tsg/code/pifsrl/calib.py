"""Calibration and online conformal certification helpers for the end-to-end experiments.

* `collect`, `train_wm`, `conformal_margins` are the one-step margin procedure of scripts/a5_margin_cost.py in function form.
* `JointACI` runs two adaptive-conformal trackers (voltage channel, rating-normalised thermal channel), each at level alpha/2,
  so that by the union bound the joint miss frequency is at most alpha (Theorem 1 of docs/NEW_EXPERIMENTS.md).
* `step_scores` (with `margins=`) also returns the model-predicted infeasibility indicator used by the refined Theorem 1.
* `step_scores` computes, for the action that was actually executed, the two conformal scores
      s_v = max_i |v_AC,i - v_hat,i| ,     s_s = max_b (S_AC,b - S_hat,b)_+ / S_max,b
  where v_hat, S_hat are the predictions that the safety layer's rows were built from.
"""
from __future__ import annotations

import numpy as np
import torch

from .agents.baselines import RuleBasedPolicy
from .agents.replay import ReplayBuffer
from .agents.trainer import run_episode, buffer_dims
from .models.world_model import WMConfig, WorldModel
from .physics.powerflow import solve_bfs
from .safety.adaptive import AdaptiveConformal

KINDS = ["edf_cap_1.0", "edf_cap_0.6", "edf_cap_0.4", "uncontrolled"]


def collect(env, fbase, dates, base_seed, kinds=KINDS):
    """One-step transitions under four rules (one rule per day, cycling)."""
    buf = ReplayBuffer(400000, buffer_dims(env), "cpu")
    for i, d in enumerate(dates):
        run_episode(env, RuleBasedPolicy(kinds[i % len(kinds)], env, seed=base_seed + i, fbase=fbase), buffer=buf, seed=base_seed + i, collect=True, date=d)
    return buf.all()


def train_wm(env, fbase, tr, mode, seed, steps):
    """mode in {'fbase_only','residual'}; the residual is grid-only (lambda_soc = 0)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    wm = WorldModel(fbase, env.feeder, WMConfig(mode=mode), allow_reactive=False)
    if mode != "fbase_only":
        wm.cfg.lambda_soc = 0.0
        n = len(tr["soc"])
        for _ in range(steps):
            ix = rng.choice(n, 256)
            wm.update({k: v[ix] for k, v in tr.items()})
    return wm


def errs(wm, b, smax):
    with torch.no_grad():
        o = wm.predict(b["act_phys"], b["p_exo"], b["q_exo"], b["soc"], b["cap"], b["occ"], b["price"])
    return (o["v_hat"] - b["v_true"]).abs().max(1).values, ((b["s_true"] - o["s_hat"]).clamp_min(0) / smax).max(1).values


def conformal_margins(wm, cal, smax, alpha=0.01):
    """Split-conformal margins from half of the calibration transitions; coverage is checked on the other half."""
    ev, es = errs(wm, cal, smax)
    h = len(ev) // 2
    q = lambda x, al: float(torch.quantile(x[:h], 1 - al))
    out = {"tau_v": q(ev, alpha), "tau_s": q(es, alpha)}
    out["cover_v_check"] = float((ev[h:] <= out["tau_v"]).float().mean())
    out["cover_s_check"] = float((es[h:] <= out["tau_s"]).float().mean())
    out["scores_v"], out["scores_s"] = ev.numpy(), es.numpy()
    return out


class JointACI:
    """Voltage and thermal ACI trackers at level alpha/2 each (union bound => joint level alpha)."""

    def __init__(self, alpha, gamma, window, init_v, init_s):
        self.alpha, self.gamma = alpha, gamma
        self.v = AdaptiveConformal(alpha / 2, gamma, window, init_v)
        self.s = AdaptiveConformal(alpha / 2, gamma, window, init_s)

    def margins(self):
        return self.v.margin(), self.s.margin()

    def update(self, sv, ss):
        self.v.update(float(sv))
        self.s.update(float(ss))

    def stats(self):
        T = len(self.v.err_hist)
        ev, es = np.array(self.v.err_hist), np.array(self.s.err_hist)
        ai = self.alpha / 2
        term = (max(ai, 1 - ai) + self.gamma) / (self.gamma * max(T, 1))
        any_miss = np.maximum(ev, es)
        return {"T": T, "miss_v": float(ev.mean()) if T else float("nan"), "miss_s": float(es.mean()) if T else float("nan"),
                "miss_any": float(any_miss.mean()) if T else float("nan"),
                "bound_joint": float(self.alpha + 2 * term), "finite_T_term_each": float(term)}


def _rows_unsatisfied(o, env, smax, tv, ts, tol=1e-6):
    """True if the model's prediction `o` breaks a TIGHTENED row: v_hat > v_max - tv, v_hat < v_min + tv, or S_hat > (1 - ts) S_max."""
    vh, sh = o["v_hat"][0], o["s_hat"][0]
    pv = max(float((vh - (env.cfg.v_max - tv)).max()), float(((env.cfg.v_min + tv) - vh).max()))
    ps = float(((sh - (1.0 - ts) * smax) / smax).max())
    return bool(pv > tol or ps > tol)


def step_scores(env, wm, ctx, meta, a_phys, soc_before, p_exo, q_exo, price, smax, margins=None, p_exo_true=None, q_exo_true=None):
    """Conformal scores of the executed action (computed BEFORE env.step so the pre-step state is used).
    margins=(tv, ts) additionally returns two model-side flags (see docs/SAFETY_METRICS.md):
      F  (`infeasible`)      the EXECUTED action does not satisfy the tightened rows according to the model the rows were built from;
      F0 (`infeasible_idle`) even the ZERO-charging action would not satisfy them (the margin has eaten all base-load headroom: nothing the controller
                             does can satisfy the tightened rows at this step)."""
    tt = lambda x: torch.as_tensor(np.atleast_2d(np.asarray(x, dtype=np.float32)))
    p_ev, q_ev = env.split_action(a_phys)
    pt, qt = (p_exo if p_exo_true is None else p_exo_true), (q_exo if q_exo_true is None else q_exo_true)       # the grid answers with the TRUE demand; the model is fed the MEASURED one (differ only under FDI)
    pf = solve_bfs(env.feeder, pt - env.A @ p_ev, qt - env.A @ q_ev, v0=env.cfg.v_sub)
    args = (tt(a_phys), tt(p_exo), tt(q_exo), tt(soc_before), tt(meta["cap_pu_h"]), tt(ctx["occupied"]), torch.as_tensor([float(price)], dtype=torch.float32))
    with torch.no_grad():
        o = wm.predict(*args)
    v_true, s_true = torch.as_tensor(np.asarray(pf.v[0]), dtype=torch.float32), torch.as_tensor(np.asarray(pf.s_branch[0]), dtype=torch.float32)
    sv = float((o["v_hat"][0] - v_true).abs().max())
    ss = float(((s_true - o["s_hat"][0]).clamp_min(0) / smax).max())
    if margins is None:
        return sv, ss
    tv, ts = margins
    with torch.no_grad():
        o0 = wm.predict(tt(np.zeros_like(a_phys)), *args[1:])
    return sv, ss, _rows_unsatisfied(o, env, smax, tv, ts), _rows_unsatisfied(o0, env, smax, tv, ts)


def audit_certificate(rec, tol=1e-6):
    """Step-level audit of the logical chain behind Theorem 1, from the arrays recorded by e2e.run_live.
    Claim being checked at EVERY step:  (exact-AC violation) and not F   =>   (voltage score > tv) or (thermal score > ts)   [a conformal miss].
    `counterexamples` must be 0 (up to `tol` of float32 round-off); a non-zero value means the implication is violated and the theorem's premise (rows built
    from the same model the scores use) does not hold in this run.  All rates are fractions of steps."""
    g = lambda k: np.asarray(rec[k], float)
    n = len(g("viol_step"))
    if n == 0:
        return {"n_steps": 0}
    V = g("viol_mag") > tol
    F, F0 = g("infeas_step") > 0.5, g("infeas_idle_step") > 0.5
    miss = (g("sv") > g("tv") + 0.0) | (g("ss") > g("ts") + 0.0)
    ce = V & ~F & ~miss
    return {"n_steps": n, "V_rate": float(V.mean()), "V_any_rate": float(g("viol_step").mean()), "F_rate": float(F.mean()), "F0_idle_infeasible_rate": float(F0.mean()),
            "V_and_not_F_rate": float((V & ~F).mean()), "V_and_F_rate": float((V & F).mean()), "miss_any_rate": float(miss.mean()),
            "counterexamples": int(ce.sum()), "tv_mean": float(g("tv").mean()), "tv_max": float(g("tv").max()), "ts_mean": float(g("ts").mean()), "ts_max": float(g("ts").max()),
            "definition": "V: exact-AC violation above 1e-6 (p.u.); F: executed action breaks the tightened rows in the model; F0: even zero charging does; miss: score exceeded the margin used."}
