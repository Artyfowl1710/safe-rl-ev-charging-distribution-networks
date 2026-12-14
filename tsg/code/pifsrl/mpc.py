"""Model-predictive-control baselines (myopic, short-horizon, full-day) for the EV-hub dispatch problem.

WHY THIS EXISTS (reviewer-facing rationale).  The paper's references are a capped-EDF heuristic and learners.  The standard NON-learning comparator for
this exact problem is a receding-horizon optimisation that uses the same prices and the same LinDistFlow rows.  This module provides it, in three
flavours that share one LP:

    horizon H = 1      "myopic"   one-step price-aware dispatch (network-aware, with a deliverability terminal condition)
    horizon H = 4..16  "short"    1-4 h lookahead
    horizon H = 0/None "full"     receding horizon to the end of the day (no arrival forecast)

INFORMATION MODEL (identical to what the learned policy sees, so the comparison is fair):
  * known: sessions CONNECTED NOW (rating, SoC, target, departure), day-ahead prices, exogenous feeder load (through the rows G_t p <= h_t, which are the
    SAME tightened rows, built with the same calibrated margins, that the twin / safety layer use);
  * NOT known: future arrivals (no forecast).  This is deliberately generous in prices/load and strict in arrivals; state it in the paper.
  * departure times: true by default; `DepNoise` perturbs what the controller BELIEVES (physics always uses the true departure).

LP (per replan, variables P[tau,j] >= 0 over the window, deficit u_j >= 0, running peak):
    min  sum_{tau,j} (price_{t+tau} - V_j) * S*dt * P[tau,j]  +  c_unmet * sum_j u_j  +  demand_charge * peak  (+ tiny earliest-first tie-break)
    s.t. 0 <= P[tau,j] <= rate;      G_{t+tau}[:,act] P[tau] <= h_{t+tau}                       (network rows, p-columns)
         soc_j + a_j * sum_tau P[tau,j] <= soc_max                                               (a_j = eta*dt / c_pu_j, eta = eta_ch - derate)
         u_j >= cap_j * (tgt_j - soc_j - a_j * sum P[.,j] - can_after_j)                          (unmet energy; can_after: what the session can still absorb
                                                                                                   after the window, at `after_rate_frac` x rated power)
         S * sum_j P[tau,j] <= peak,   peak >= running peak already paid today
    V_j = cheapest known price in the part of the session that lies AFTER the window (terminal value of stored energy; 0 if the session ends inside
    the window), so a short horizon still defers energy to cheap hours when the session allows it.

The LP is solved with HiGHS through scipy.optimize.linprog (sparse); no cvxpy overhead.  The action returned is the first row of the plan; the deployed
exact QP safety layer then projects it exactly as for every other method (run it with project=True for the headline rows, project=False to count raw violations).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


# ----------------------------------------------------------------------------------------------------------------------------------------------
#  departure-time uncertainty (what the controller believes about when a vehicle leaves)
# ----------------------------------------------------------------------------------------------------------------------------------------------
class DepNoise:
    """Per-session additive error (in 15-min steps) on the BELIEVED remaining dwell time, drawn once at arrival and held fixed for the session.
    offset(k, t_arr) is a deterministic function of (seed, slot, arrival step) so the live environment and the frozen day arrays agree without sharing
    Python object ids.  sigma_steps is the std of a zero-mean Gaussian rounded to whole steps.  The physics never sees this: vehicles still leave at
    their true departure step; only observers (policies, MPC, EDF ordering) use the perturbed value."""

    def __init__(self, sigma_steps: float, seed: int = 0):
        self.sigma, self.seed = float(sigma_steps), int(seed)
        self._cache = {}

    def offset(self, k: int, t_arr: int) -> int:
        key = (int(k), int(t_arr))
        if key not in self._cache:
            rng = np.random.default_rng([self.seed, int(k), int(t_arr)])
            self._cache[key] = int(np.round(rng.normal(0.0, self.sigma)))
        return self._cache[key]

    def table(self, day) -> np.ndarray:
        """(T,K) integer offsets aligned with a frozen day dict (pifsrl.diffenv.extract_day): constant along each session run."""
        occ, sid = np.asarray(day["occ"]).astype(bool), np.asarray(day["sid"])
        T, K = occ.shape
        off = np.zeros((T, K), dtype=np.int64)
        for k in range(K):
            t = 0
            while t < T:
                if not occ[t, k]:
                    t += 1
                    continue
                t0 = t
                while t < T and occ[t, k] and sid[t, k] == sid[t0, k]:
                    t += 1
                off[t0:t, k] = self.offset(k, t0)
        return off


def run_lengths(occ, sid) -> np.ndarray:
    """RL[t,k] = number of remaining steps (including t) of the session in slot k at time t (0 if the slot is empty)."""
    occ = np.asarray(occ).astype(bool)
    T, K = occ.shape
    rl = np.zeros((T, K), dtype=np.int64)
    for t in range(T - 1, -1, -1):
        for k in range(K):
            if not occ[t, k]:
                continue
            same_next = t + 1 < T and occ[t + 1, k] and sid[t + 1, k] == sid[t, k]
            rl[t, k] = 1 + (rl[t + 1, k] if same_next else 0)
    return rl


# ----------------------------------------------------------------------------------------------------------------------------------------------
#  the window LP (pure numpy: unit-testable without an environment)
# ----------------------------------------------------------------------------------------------------------------------------------------------
def solve_window(*, price, G, h, rate, soc, tgt, cap_kwh, rl_obs, H, s_base_kw, dt, eta, soc_max, c_unmet, demand_charge, peak_kw_running,
                 after_rate_frac=0.8, tie_eps=1e-4, terminal_value=True, peak_floor_kw=0.0):
    """Solve one receding-horizon LP.

    price (W,) $/kWh for steps t..t+W-1 where W >= window length;   G (W,m,K), h (W,m) network rows for the same steps (h >= 0);
    rate (K,) per-slot rated power (p.u.) at the current step;       soc, tgt (K,);   cap_kwh (K,);
    rl_obs (K,) BELIEVED remaining steps of the session in each slot (0 = empty slot);   H = window length cap (steps).
    peak_floor_kw: lower bound on the day peak implied by deadline feasibility of the CURRENTLY connected vehicles (Optimal-Available budget).  Without it a short
    window sees every kW as a new peak (demand charge) and defers everything to the last step: the floor is what makes a myopic/short-horizon MPC sensible.
    Returns (P (Hw,K) planned power in p.u., info dict) or (None, info) if the LP fails."""
    K = len(rate)
    act = [j for j in range(K) if rl_obs[j] > 0 and rate[j] > 1e-12]
    info = {"n_active": len(act), "status": "empty"}
    if not act:
        return np.zeros((1, K)), info
    L = {j: int(min(H, rl_obs[j], len(price))) for j in act}
    after = {j: int(rl_obs[j] - L[j]) for j in act}
    Hw = max(L.values())
    price = np.asarray(price, float)
    # variable layout: P[tau,j] for tau < L_j, then u_j, then peak
    idx, n = {}, 0
    for j in act:
        for tau in range(L[j]):
            idx[(tau, j)] = n
            n += 1
    nP = n
    uidx = {j: nP + i for i, j in enumerate(act)}
    ipeak = nP + len(act)
    nv = ipeak + 1
    c = np.zeros(nv)
    lb, ub = np.zeros(nv), np.full(nv, np.inf)
    a_j, V_j, can_j = {}, {}, {}
    for j in act:
        c_pu = max(cap_kwh[j], 1e-6) / s_base_kw
        a_j[j] = dt * eta / c_pu
        if terminal_value and after[j] > 0:
            lo_, hi_ = L[j], min(len(price), L[j] + after[j])
            V_j[j] = float(price[lo_:hi_].min()) if hi_ > lo_ else 0.0
        else:
            V_j[j] = 0.0
        can_j[j] = a_j[j] * rate[j] * after_rate_frac * after[j]
        for tau in range(L[j]):
            i = idx[(tau, j)]
            c[i] = (price[tau] - V_j[j]) * s_base_kw * dt + tie_eps * tau * s_base_kw * dt
            ub[i] = rate[j]
        c[uidx[j]] = c_unmet
    c[ipeak] = demand_charge
    lb[ipeak] = max(float(peak_kw_running), float(peak_floor_kw), 0.0)      # day peak can never be below what is already paid, nor below the deadline-feasibility floor

    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(entries, b):
        nonlocal r
        for ci, v in entries:
            rows.append(r); cols.append(ci); vals.append(v)
        rhs.append(b); r += 1

    for tau in range(Hw):                                                    # network rows (only rows that can bind)
        js = [j for j in act if tau < L[j]]
        if not js:
            continue
        Gs = np.asarray(G[tau])[:, js]
        ubs = np.array([rate[j] for j in js])
        reach = (np.abs(Gs) * ubs[None, :]).sum(1)
        for i in np.where(reach > np.asarray(h[tau]) - 1e-9)[0]:
            add([(idx[(tau, j)], float(Gs[i, q])) for q, j in enumerate(js) if abs(Gs[i, q]) > 1e-14], float(h[tau][i]))
        add([(idx[(tau, j)], s_base_kw) for j in js] + [(ipeak, -1.0)], 0.0)    # peak
    for j in act:
        Pj = [idx[(tau, j)] for tau in range(L[j])]
        add([(i, a_j[j]) for i in Pj], float(soc_max - soc[j]))                  # SoC cap
        need_after = (tgt[j] - soc[j] - can_j[j]) * cap_kwh[j]                    # u >= need_after - cap*a*sum P
        add([(i, -cap_kwh[j] * a_j[j]) for i in Pj] + [(uidx[j], -1.0)], -float(need_after))
    A = sparse.coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    res = linprog(c, A_ub=A, b_ub=np.array(rhs), bounds=list(zip(lb, [None if np.isinf(x) else x for x in ub])), method="highs")
    info["status"] = res.message if res.status != 0 else "optimal"
    info["lp_status"] = int(res.status)
    if res.status != 0 or res.x is None:
        return None, info
    P = np.zeros((Hw, K))
    for (tau, j), i in idx.items():
        P[tau, j] = res.x[i]
    info["obj"] = float(res.fun)
    return P, info


# ----------------------------------------------------------------------------------------------------------------------------------------------
#  live controller (callable policy, drop-in for e2e.LivePolicy / RuleBasedPolicy)
# ----------------------------------------------------------------------------------------------------------------------------------------------
class HorizonMPC:
    """Receding-horizon controller.  `su` is the e2e.Setup, `day` the frozen day dict (pifsrl.diffenv.extract_day) whose rows G,h already carry the
    calibrated tightened margins; the live SoC and running peak come from the environment.  horizon: steps (1 = myopic; 0/None = rest of the day)."""

    def __init__(self, su, day, horizon=1, replan_every=0, after_rate_frac=0.8, eta_derate=0.0132, dep_noise: DepNoise | None = None):
        self.su, self.d = su, day
        self.H = int(horizon) if horizon else 0
        self.replan_every = int(replan_every) if replan_every else (1 if (self.H and self.H <= 16) else (4 if not self.H else 2))
        self.after_rate_frac, self.eta_derate = after_rate_frac, eta_derate
        self.rl = run_lengths(day["occ"], day["sid"])
        self.off = dep_noise.table(day) if (dep_noise is not None and dep_noise.sigma > 0) else None
        self.T, self.K = day["T"], day["K"]
        self._plan, self._t0, self._sig = None, -10 ** 9, None
        self.n_solves, self.n_fail, self.solve_s = 0, 0, 0.0

    @staticmethod
    def _peak_floor(env, cfg, S):
        """Smallest constant site budget (kW) that lets earliest-deadline-first finish every connected vehicle by its (believed) deadline, ignoring future arrivals:
        the Optimal-Available budget of the existing heuristic (RuleBasedPolicy._oa_budget).  Uses env._slot_arrays, so believed-departure noise is respected."""
        from .agents.baselines import RuleBasedPolicy
        lo, hi = env.action_bounds(); k = env.k_max
        _, cap, t_rem, soc_tgt = env._slot_arrays()
        need = np.maximum(0.0, soc_tgt - env.soc) * (np.maximum(cap, 1e-6) / S) / max(cfg.eta_ch, 1e-6)
        return float(RuleBasedPolicy._oa_budget(env, need, t_rem, hi[:k])) * S

    def _believed_rl(self, t):
        rl = self.rl[t].copy()
        if self.off is not None:
            rl = np.where(rl > 0, np.maximum(1, rl + self.off[t]), 0)
            rl = np.minimum(rl, self.T - t)      # believed departure cannot lie beyond the end of the episode
        return rl

    def __call__(self):
        import time as _time
        su, env, cfg, d = self.su, self.su.env, self.su.cfg, self.d
        t, K, S = int(env.t), self.K, self.su.S
        occ = np.asarray(d["occ"][t]).astype(bool)
        sig = frozenset((k, int(d["sid"][t, k])) for k in range(K) if occ[k])
        need_replan = (self._plan is None) or (t - self._t0 >= self.replan_every) or (not sig <= (self._sig or frozenset()))
        soc = np.asarray(env.soc[:K], float)
        if need_replan:
            Hcap = self.H if self.H else (self.T - t)
            rl_obs = self._believed_rl(t)
            W = int(max(1, min(self.T - t, int(rl_obs.max()))))                       # rows/prices needed: up to the latest believed departure
            floor_kw = self._peak_floor(env, cfg, S)
            t0 = _time.perf_counter()
            P, info = solve_window(price=d["price"][t:t + W], G=d["G"][t:t + W], h=d["h"][t:t + W], rate=np.asarray(d["rate"][t], float), soc=soc,
                                   tgt=np.asarray(d["tgt"][t], float), cap_kwh=np.asarray(d["cap_kwh"][t], float), rl_obs=rl_obs, H=Hcap, s_base_kw=S,
                                   dt=cfg.dt_h, eta=cfg.eta_ch - self.eta_derate, soc_max=cfg.soc_max, c_unmet=cfg.c_unmet, demand_charge=cfg.demand_charge,
                                   peak_kw_running=float(getattr(env, "peak_kw", 0.0)), after_rate_frac=self.after_rate_frac, peak_floor_kw=floor_kw)
            self.solve_s += _time.perf_counter() - t0
            self.n_solves += 1
            if P is None:
                self.n_fail += 1
            self._plan, self._t0, self._sig = P, t, sig
        i = t - self._t0
        rate_t = np.asarray(d["rate"][t], float)
        head = (cfg.soc_max - soc).clip(min=0) * (np.asarray(d["cap_kwh"][t], float).clip(min=1e-6) / S) / (cfg.eta_ch * cfg.dt_h)
        pmax = np.minimum(rate_t, head) * occ
        if self._plan is None or i >= len(self._plan):
            p = pmax.copy()                                                  # LP failed: plug-and-charge (the exact QP wrapper stays on)
        else:
            p = np.clip(self._plan[i], 0.0, pmax)
        return p
