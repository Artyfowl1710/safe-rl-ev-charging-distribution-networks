"""Measurement false-data-injection (FDI) threat model, anomaly detectors and a black-box attacker for the safety layer of PIFSRL-V2G.

Positioning (docs/FDI_THREAT_MODEL.md).  PHANTOM (Haider et al., ASIA CCS '26) studies stealthy FDI against a federated-PINN charging management
system and learns the attack with DQN+SAC.  Here the same measurement channels are attacked, but the object studied is the DEFENDED controller:
a learned policy behind the QP safety layer with conformal margins.  The attacker corrupts what the CMS *measures* (EVSE-side state of charge and
the demand at the charging buses); the physics (the exact AC solve in V2GEnv) is NEVER corrupted, so every violation we count is a true violation.

Channels (PHANTOM Sec. 3.1, same magnitude ranges):
  SOC     measured = clip(soc * (1 + a_soc), 0, 1)     a_soc <= 0.10      -> premature termination / lost service, no direct grid effect
  demand  measured = p_exo * (1 - a_p)                  a_p in [0.10, 0.15] -> QP rows built from a LOWER load than the truth: the grid-side attack
Not modelled: frequency (no transmission layer here) and feeder voltage telemetry (assumed uncompromised: PHANTOM Assumptions II-III restrict the
attacker to EVCS-node sensors).  Attacks never touch the physics.

Stealth: per-step change of the attack level is limited to `tau` (PHANTOM eq. 21-24) and measured values stay inside physical bounds (eq. 25-28).

The attacker here is a gradient-free random/coordinate search over the attack parameters (`search_attack`).  It is a stand-in for PHANTOM's DQN/SAC
attacker, NOT a reproduction of it; it is evaluated on days disjoint from the days it was fitted on.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

import numpy as np

PROFILES = ("static", "ramp", "osc")


@dataclass
class FDIAttack:
    alpha_p: float = 0.0          # demand under-report fraction (0.10-0.15 in PHANTOM)
    alpha_soc: float = 0.0        # SOC over-report fraction (<= 0.10 in PHANTOM)
    profile: str = "static"       # static | ramp | osc
    t0: float = 0.0               # start, fraction of the horizon
    dur: float = 1.0              # duration, fraction of the horizon
    tau: float = 1.0              # stealth: max change of the level (0..1) per step
    n_cycles: float = 3.0         # oscillation cycles in the window
    bus_frac: float = 1.0         # fraction of charging hubs the attacker can reach (accessibility A_b)
    rho: float = 0.0              # TELEMETRY MASKING: fraction of the model-vs-grid residual hidden from the conformal/ACI feedback (reported score = score*(1-rho*level))
    scope: str = "hub"            # demand channel: 'hub' = only the charging-hub buses, 'feeder' = the feeder-wide demand measurement the CMS reads (stronger attacker)

    def __post_init__(self):
        assert self.profile in PROFILES
        self.reset()

    # ------------------------------------------------------------------ binding / state
    def reset(self):
        self._prev, self._cache, self.log = 0.0, {}, []

    def bind(self, env):
        hubs = np.asarray(env.hub_buses, int)
        n = max(1, int(round(self.bus_frac * len(hubs)))) if self.bus_frac > 0 else 0
        self.buses = hubs[:n]                                            # hubs are ordered electrically weakest first: the attacker picks the worst
        self.slot_mask = (env.A[self.buses, :].sum(0) > 0) if n else np.zeros(env.k_max, bool)
        self.d_buses = np.arange(env.n_bus) if (self.scope == "feeder" and n) else self.buses
        self.H = env.cfg.horizon
        self.env = env
        return self

    def mask_scores(self, t: int, sv: float, ss: float):
        """What the attacker lets the conformal/ACI feedback see: the residual is shrunk by rho*level (hiding model error so that ACI relaxes the margin)."""
        if self.rho <= 0 or t not in self._cache:
            return sv, ss
        f = 1.0 - self.rho * self._rho_level(t)
        return sv * f, ss * f

    def _rho_level(self, t: int) -> float:
        return self._cache[t][3]

    @property
    def active(self) -> bool:
        return self.alpha_p > 0 or self.alpha_soc > 0 or self.rho > 0

    def level(self, t: int) -> float:
        """Attack intensity in [0,1] at step t after the stealth rate limit (stateful: call once per t; `measure` caches)."""
        a, b = self.t0 * self.H, (self.t0 + self.dur) * self.H
        if not (a <= t < b) or not self.active:
            target = 0.0
        elif self.profile == "static":
            target = 1.0
        elif self.profile == "ramp":
            target = (t - a + 1) / max(b - a, 1.0)
        else:
            target = 0.5 * (1.0 + np.sin(2 * np.pi * self.n_cycles * (t - a) / max(b - a, 1.0) - np.pi / 2))
        lvl = float(np.clip(target, self._prev - self.tau, self._prev + self.tau))
        self._prev = lvl
        return lvl

    # ------------------------------------------------------------------ the corrupted measurement
    def measure(self, t: int, soc: np.ndarray, p_exo: np.ndarray, q_exo: np.ndarray):
        """Returns (soc_meas, p_meas, q_meas, level).  Idempotent in t (several consumers query the same step)."""
        if t in self._cache:
            return self._cache[t]
        lvl = self.level(t)
        s, p, q = soc.copy(), p_exo.copy(), q_exo.copy()
        if lvl > 0:
            if self.alpha_soc > 0 and self.slot_mask.any():
                s[self.slot_mask] = np.clip(s[self.slot_mask] * (1.0 + self.alpha_soc * lvl), 0.0, 1.0)
            if self.alpha_p > 0 and len(self.d_buses):
                f = 1.0 - self.alpha_p * lvl
                p[self.d_buses] *= f
                q[self.d_buses] *= f
        self._cache[t] = (s, p, q, lvl)
        return self._cache[t]

    def params(self) -> Dict:
        return {k: v for k, v in asdict(self).items()}


# ====================================================================== running an episode under attack
class attacked_view:
    """Context manager: while active, the controller-side ctx builder (trainer._make_ctx) returns the CORRUPTED measurements, optionally with the
    demand rows planned for a bounded under-report (`robust_alpha`: p_plan = p_meas / (1 - robust_alpha) on the exposed buses).  The physics is untouched."""

    def __init__(self, env, attack: Optional[FDIAttack], robust_alpha: float = 0.0):
        self.env, self.attack, self.robust = env, attack, float(robust_alpha)

    def make_ctx(self, orig):
        env, atk, rob = self.env, self.attack, self.robust

        def _mk(e):
            rob_eff = rob + float(getattr(e, "_fs_rob", 0.0))
            if atk is None and rob_eff == 0.0:
                return orig(e)
            t = min(e.t, e.cfg.horizon - 1)
            soc0, p0, q0 = e.soc.copy(), e.p_exo[t].copy(), e.q_exo[t].copy()
            if atk is not None:
                sm, pm, qm, _ = atk.measure(e.t, soc0, p0, q0)
            else:
                sm, pm, qm = soc0, p0, q0
            if rob_eff > 0:
                buses = np.arange(e.n_bus)             # the defender does NOT know the attacker's scope: it plans every bus for the bounded under-report
                pm, qm = pm.copy(), qm.copy(); pm[buses] /= (1.0 - rob_eff); qm[buses] /= (1.0 - rob_eff)
            e.soc[:] = sm; e.p_exo[t] = pm; e.q_exo[t] = qm
            try:
                out = orig(e)
            finally:
                e.soc[:] = soc0; e.p_exo[t] = p0; e.q_exo[t] = q0
            return out
        return _mk


class AttackedPolicy:
    """Wraps a live policy so that it reads the corrupted SOC (the learned policy consumes SOC as a feature)."""

    def __init__(self, env, pol, attack: Optional[FDIAttack]):
        self.env, self.pol, self.atk = env, pol, attack
        self.last = None

    def __getattr__(self, k):
        return getattr(self.pol, k)

    def __setattr__(self, k, v):
        if k == "last" and "pol" in self.__dict__:
            self.pol.last = v
        object.__setattr__(self, k, v)

    def __call__(self):
        e, atk = self.env, self.atk
        if atk is None or not atk.active:
            return self.pol()
        t = min(e.t, e.cfg.horizon - 1)
        sm, _, _, _ = atk.measure(e.t, e.soc.copy(), e.p_exo[t].copy(), e.q_exo[t].copy())
        soc0 = e.soc.copy()
        e.soc[:] = sm
        try:
            return self.pol()
        finally:
            e.soc[:] = soc0


# ====================================================================== anomaly detectors on the MEASURED stream
def stream_features(rec: Dict[str, list]) -> np.ndarray:
    """Per-step features of the measured stream: mean SOC of occupied slots, hub demand, and their first differences (PHANTOM's ADM features)."""
    soc, pe = np.asarray(rec["soc_mean"], float), np.asarray(rec["hub_p"], float)
    d = lambda x: np.concatenate([[0.0], np.diff(x)])
    return np.stack([soc, pe, d(soc), d(pe)], 1)


class RuleADM:
    """Layer 1 of PHANTOM's ADM: bounds + rate-of-change thresholds (eq. 21-28), set from benign data at a high quantile."""

    def fit(self, feats: List[np.ndarray], q: float = 0.999):
        F = np.concatenate(feats)
        self.lo, self.hi = F.min(0) - 1e-9, F.max(0) + 1e-9
        self.rate = np.quantile(np.abs(F[:, 2:]), q, axis=0) * 1.05 + 1e-9
        return self

    def flags(self, F: np.ndarray) -> np.ndarray:
        return ((F[:, :2] < self.lo[:2]) | (F[:, :2] > self.hi[:2])).any(1) | (np.abs(F[:, 2:]) > self.rate).any(1)

    def score(self, F: np.ndarray) -> np.ndarray:
        """Continuous score (>1 means a hard rule is broken): max over features of |dx|/rate and of the normalised bound excess."""
        span = np.maximum(self.hi[:2] - self.lo[:2], 1e-9)
        out = np.maximum(np.maximum(self.lo[:2] - F[:, :2], F[:, :2] - self.hi[:2]).clip(min=0) / span, 0).max(1) * 10.0
        return np.maximum(out, (np.abs(F[:, 2:]) / self.rate).max(1))


class IForestADM:
    """Layer 2 of PHANTOM's ADM: isolation forest on the benign measurement features."""

    def fit(self, feats: List[np.ndarray], contamination: float = 0.01, seed: int = 0):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=100, contamination=contamination, random_state=seed).fit(np.concatenate(feats))
        return self

    def flags(self, F: np.ndarray) -> np.ndarray:
        return self.m.predict(F) < 0

    def score(self, F: np.ndarray) -> np.ndarray:
        return -self.m.decision_function(F)


class LSTMADM:
    """Layer 3 of PHANTOM's ADM, scaled down (hidden 32 instead of 128, window 10): an LSTM trained on benign streams to predict the next feature vector; the
    score is the standardised squared prediction error.  Purely a measurement-statistics detector (no physics)."""

    def __init__(self, window: int = 10, hidden: int = 32, epochs: int = 40, seed: int = 0):
        self.w, self.h, self.epochs, self.seed = window, hidden, epochs, seed

    def fit(self, feats: List[np.ndarray]):
        import torch
        torch.manual_seed(self.seed)
        F = np.concatenate(feats); self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        X, Y = [], []
        for f in feats:
            z = (f - self.mu) / self.sd
            for t in range(self.w, len(z)):
                X.append(z[t - self.w:t]); Y.append(z[t])
        X, Y = torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)
        d = F.shape[1]
        self.lstm, self.head = torch.nn.LSTM(d, self.h, batch_first=True), torch.nn.Linear(self.h, d)
        opt = torch.optim.Adam(list(self.lstm.parameters()) + list(self.head.parameters()), lr=5e-3)
        for _ in range(self.epochs):
            for ix in torch.randperm(len(X)).split(256):
                opt.zero_grad(); o, _ = self.lstm(X[ix]); loss = ((self.head(o[:, -1]) - Y[ix]) ** 2).mean(); loss.backward(); opt.step()
        with torch.no_grad():
            o, _ = self.lstm(X); e = ((self.head(o[:, -1]) - Y) ** 2).mean(1)
        self.scale = float(e.mean() + 1e-9)
        return self

    def score(self, F: np.ndarray) -> np.ndarray:
        import torch
        z = (F - self.mu) / self.sd; out = np.zeros(len(z))
        if len(z) <= self.w: return out
        X = torch.tensor(np.array([z[t - self.w:t] for t in range(self.w, len(z))]), dtype=torch.float32)
        with torch.no_grad():
            o, _ = self.lstm(X); e = ((self.head(o[:, -1]) - torch.tensor(z[self.w:], dtype=torch.float32)) ** 2).mean(1).numpy()
        out[self.w:] = e / self.scale
        return out


class ResidualADM:
    """Physics-residual detector (ours; the part a measurement-only ADM cannot do).  It uses two residuals that the controller already computes:
       r_v, r_s : the conformal scores of the executed action (model-predicted vs exact-AC voltage / rating-normalised flow) -- the model is fed the
                  MEASURED demand, the grid answers with the TRUE one, so an under-reported demand shows up as a large score;
       r_soc    : SOC-dynamics consistency, |measured dSOC - eta*p*dt/C| on slots occupied at both steps.
       Thresholds are quantiles of the same residuals on benign days (the per-step false-alarm rate is therefore calibrated to 1 - q on the calibration days)."""

    def fit(self, recs: List[Dict[str, list]], q: float = 0.99):
        g = lambda k: np.concatenate([np.asarray(r[k], float) for r in recs])
        self.th = {k: float(np.quantile(g(k), q)) for k in ("sv", "ss", "r_soc")}
        return self

    def flags(self, rec: Dict[str, list]) -> np.ndarray:
        g = lambda k: np.asarray(rec[k], float)
        return (g("sv") > self.th["sv"]) | (g("ss") > self.th["ss"]) | (g("r_soc") > self.th["r_soc"])

    def score(self, rec: Dict[str, list], parts=("sv", "ss", "r_soc")) -> np.ndarray:
        """Continuous score: max over the residual channels of residual / benign-q99 (>1 = flag).  `parts` allows channel ablations."""
        g = lambda k: np.asarray(rec[k], float)
        return np.max([g(k) / max(self.th[k], 1e-12) for k in parts], axis=0)


class MeterConsistencyADM:
    """Check reported SoC against separately metered grid-side charging energy.

    Meter entry i covers the interval from SoC sample i to sample i+1. Energy
    is in kWh, SoC is a fraction, and battery capacity uses the same EV or
    cluster units as the meter. Efficiency is the nominal charging efficiency.
    """

    def score(self, reported_soc, interval_kwh, capacity_kwh, charge_efficiency, *, initial_anchor=None):
        soc = np.asarray(reported_soc, dtype=float)
        energy = np.asarray(interval_kwh, dtype=float)
        if soc.ndim != 1 or not soc.size or energy.shape != (soc.size - 1,):
            raise ValueError("A session needs one energy reading per consecutive SoC sample pair")
        if not np.all(np.isfinite(soc)) or np.any((soc < 0) | (soc > 1)):
            raise ValueError("Reported SoC must be finite and lie in [0, 1]")
        if not np.all(np.isfinite(energy)) or not np.isfinite(capacity_kwh) or capacity_kwh <= 0:
            raise ValueError("Meter values must be finite and capacity must be positive and finite")
        if not 0 < charge_efficiency <= 1:
            raise ValueError("Charging efficiency must lie in (0, 1]")

        meter_increment = energy * (charge_efficiency / capacity_kwh)
        if initial_anchor is None:
            # The first report has no preceding interval. It cannot expose a
            # bias already present at connection without another measurement.
            return np.r_[np.nan, np.abs(np.diff(soc) - meter_increment)]
        if not 0 <= initial_anchor <= 1:
            raise ValueError("An independent initial SoC anchor must lie in [0, 1]")
        predicted = initial_anchor + np.r_[0.0, np.cumsum(meter_increment)]
        return np.abs(soc - predicted)

    def fit(self, benign_scores, fpr: float = 0.01):
        scores = np.asarray(benign_scores, dtype=float)
        if scores.ndim != 1 or not scores.size or not np.all(np.isfinite(scores)):
            raise ValueError("Calibration requires finite, eligible benign scores")
        if not 0 < fpr < 1:
            raise ValueError("The false-positive target must lie in (0, 1)")
        self.threshold = float(np.quantile(scores, 1.0 - fpr, method="higher"))
        return self

    def flags(self, scores):
        return np.asarray(scores, dtype=float) > self.threshold


def detection_metrics(flags: np.ndarray, attacked: np.ndarray) -> Dict[str, float]:
    attacked = attacked.astype(bool)
    out = {"alarm_any_day": float(flags.any()), "step_flag_rate": float(flags.mean()) if len(flags) else float("nan")}
    out["tpr_step"] = float(flags[attacked].mean()) if attacked.any() else float("nan")
    out["fpr_step"] = float(flags[~attacked].mean()) if (~attacked).any() else float("nan")
    k, w = 3, 8                                                           # day-level alarm: >= 3 flags within any 8 consecutive steps (a single 1 %-FPR flag per 192 steps is expected on benign days)
    out["alarm_day_3of8"] = float(len(flags) >= w and (np.convolve(flags.astype(int), np.ones(w, int), "valid") >= k).any())
    out["time_to_detect"] = float(np.argmax(flags & attacked) - np.argmax(attacked)) if (flags & attacked).any() else float("nan")
    return out


# ====================================================================== black-box attacker
def sample_attack(rng: np.random.Generator, bus_frac: float = 1.0, tau: Optional[float] = None, scope: str = "hub") -> FDIAttack:
    return FDIAttack(alpha_p=float(rng.uniform(0.05, 0.15)), alpha_soc=float(rng.choice([0.0, rng.uniform(0.02, 0.10)])), profile=str(rng.choice(PROFILES)),
                     t0=float(rng.uniform(0.0, 0.6)), dur=float(rng.uniform(0.2, 0.6)), tau=float(tau if tau is not None else rng.choice([1.0, 0.25, 0.1])),
                     n_cycles=float(rng.integers(2, 5)), bus_frac=bus_frac, scope=scope)


def search_attack(objective: Callable[[FDIAttack], float], n_iter: int, seed: int = 0, bus_frac: float = 1.0, tau: Optional[float] = None, refine: int = 0, scope: str = "hub"):
    """Maximise `objective(attack)` (e.g. true-AC violation magnitude minus a detection penalty, on attacker-training days) by random search followed by
    `refine` local perturbations of the best candidate.  Returns (best attack, history)."""
    rng = np.random.default_rng(seed)
    best, bv, hist = None, -np.inf, []
    for i in range(n_iter):
        c = sample_attack(rng, bus_frac, tau, scope); v = float(objective(c)); hist.append((c.params(), v))
        if v > bv: best, bv = c, v
    for i in range(refine):
        c = FDIAttack(**{**best.params(), "alpha_p": float(np.clip(best.alpha_p + rng.normal(0, 0.02), 0.0, 0.15)),
                         "t0": float(np.clip(best.t0 + rng.normal(0, 0.05), 0, 0.7)), "dur": float(np.clip(best.dur + rng.normal(0, 0.05), 0.1, 0.8))})
        v = float(objective(c)); hist.append((c.params(), v))
        if v > bv: best, bv = c, v
    return best, hist, bv


def analytic_voltage_shift(env, alpha: float, buses=None) -> float:
    """Worst-case LinDistFlow voltage error (pu) caused by under-reporting the base demand of `buses` (default: all) by a fraction alpha:
        max_i | sum_j (R_ij * alpha * p_j + X_ij * alpha * q_j) |,   p_j, q_j the nominal base loads (load_scale applied).
    It is a PEAK-load upper bound (loads are at their nominal peak), linear in alpha, and is the quantity the margin would have to add for a hard guarantee
    against a bounded under-report on the voltage rows.  Compare it with the conformal margin tau_v and with the headroom of the rows."""
    f = env.feeder
    p, q = f.p_load * env.cfg.load_scale, f.q_load * env.cfg.load_scale
    if buses is not None:
        m = np.zeros(len(p)); m[np.asarray(buses, int)] = 1.0; p, q = p * m, q * m
    return float(np.abs(f.R @ (alpha * p) + f.X @ (alpha * q)).max())


# ====================================================================== matched-FPR detector comparison
def thr_at_fpr(benign: np.ndarray, fpr: float) -> float:
    return float(np.quantile(benign, 1.0 - fpr))


def auc_score(neg: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUC: P(score_pos > score_neg) (ties count 1/2)."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def roc_row(cal_benign: List[np.ndarray], test_benign: List[np.ndarray], test_attacked: List[np.ndarray], attacked_masks: List[np.ndarray], fprs=(0.001, 0.01, 0.05)) -> Dict:
    """Detector scores per day -> AUC (attacked steps vs benign steps of benign test days) and, at thresholds set on benign CALIBRATION days for a target step-FPR:
    realised FPR (on benign test days), TPR (on attacked steps), time-to-detect and 3-of-8 day alarm."""
    cb = np.concatenate(cal_benign); tb = np.concatenate(test_benign)
    pos = np.concatenate([sc[m.astype(bool)] for sc, m in zip(test_attacked, attacked_masks)]) if len(test_attacked) else np.array([])
    out = {"auc": auc_score(tb, pos), "n_pos_steps": int(len(pos)), "n_neg_steps": int(len(tb)), "at_fpr": {}}
    for f in fprs:
        th = thr_at_fpr(cb, f); d = {"threshold": th, "fpr_realised": float((tb > th).mean()), "tpr": float((pos > th).mean()) if len(pos) else float("nan")}
        ms = [detection_metrics(sc > th, m) for sc, m in zip(test_attacked, attacked_masks)]
        d["time_to_detect"] = float(np.nanmean([m_["time_to_detect"] for m_ in ms])) if ms and not all(np.isnan(m_["time_to_detect"]) for m_ in ms) else float("nan")
        d["alarm_day_3of8"] = float(np.mean([m_["alarm_day_3of8"] for m_ in ms])) if ms else float("nan")
        out["at_fpr"][str(f)] = d
    return out


# ====================================================================== closed-loop learned attacker (evolution strategies)
class ESAttacker(FDIAttack):
    """Closed-loop adaptive attacker: a tiny MLP (obs -> 3 sigmoid levels) chooses, at every step and from what it can SEE (measured streams only), how hard to
    push each channel: demand under-report (<= alpha_p), SOC over-report (<= alpha_soc) and telemetry masking (<= rho).  The per-step change of every level is rate
    limited by `tau` (stealth).  It is trained by antithetic evolution strategies against the deployed system (`train_es_attacker`).  This replaces PHANTOM's
    DQN+SAC attacker by a different but comparably adaptive learner; it is NOT a reproduction of it."""
    OBS, HID, OUT = 5, 8, 3

    def __init__(self, alpha_p=0.15, alpha_soc=0.10, rho=0.5, tau=0.25, scope="feeder", bus_frac=1.0, theta=None, seed=0):
        super().__init__(alpha_p=alpha_p, alpha_soc=alpha_soc, rho=rho, tau=tau, scope=scope, bus_frac=bus_frac)
        self.dim = self.OBS * self.HID + self.HID + self.HID * self.OUT + self.OUT
        self.theta = np.zeros(self.dim) if theta is None else np.asarray(theta, float).copy()
        self.reset()

    def reset(self):
        super().reset(); self._lv = np.zeros(3); self._pmax = 1e-9; self._rl = {}

    def params(self):
        return {"kind": "ES", "alpha_p": self.alpha_p, "alpha_soc": self.alpha_soc, "rho": self.rho, "tau": self.tau, "scope": self.scope, "theta": self.theta.tolist()}

    def _net(self, o):
        i = 0; W1 = self.theta[i:i + self.OBS * self.HID].reshape(self.OBS, self.HID); i += self.OBS * self.HID
        b1 = self.theta[i:i + self.HID]; i += self.HID; W2 = self.theta[i:i + self.HID * self.OUT].reshape(self.HID, self.OUT); i += self.HID * self.OUT; b2 = self.theta[i:]
        return 1.0 / (1.0 + np.exp(-(np.tanh(o @ W1 + b1) @ W2 + b2)))

    def measure(self, t, soc, p_exo, q_exo):
        if t in self._cache:
            return self._cache[t]
        env = self.env; occ = env.occupied > 0.5
        hub_p = float(p_exo[np.asarray(env.hub_buses, int)].sum()); self._pmax = max(self._pmax, hub_p)
        obs = np.array([t / self.H, float(soc[occ].mean()) if occ.any() else 0.0, hub_p / self._pmax, float(occ.mean()), float(self._lv.mean())])
        target = self._net(obs)
        self._lv = np.clip(target, self._lv - self.tau, self._lv + self.tau)
        lp, ls, lr = [float(x) for x in self._lv]
        s, p, q = soc.copy(), p_exo.copy(), q_exo.copy()
        if self.alpha_soc > 0 and ls > 0 and self.slot_mask.any():
            s[self.slot_mask] = np.clip(s[self.slot_mask] * (1.0 + self.alpha_soc * ls), 0.0, 1.0)
        if self.alpha_p > 0 and lp > 0 and len(self.d_buses):
            f = 1.0 - self.alpha_p * lp; p[self.d_buses] *= f; q[self.d_buses] *= f
        self._rl[t] = lr
        self._cache[t] = (s, p, q, float(max(lp, ls, lr)))
        return self._cache[t]

    def _rho_level(self, t):
        return self._rl.get(t, 0.0)


def train_es_attacker(objective: Callable[["ESAttacker"], float], iters: int = 8, pop: int = 6, sigma: float = 0.5, lr: float = 0.3, seed: int = 0, attacker_cls=ESAttacker, on_iteration=None, **akw):
    """Antithetic ES (OpenAI-style, rank-shaped fitness).  `objective(attacker)` -> scalar to MAXIMISE.  Returns (best attacker, history)."""
    rng = np.random.default_rng(seed)
    a0 = attacker_cls(**akw); theta = a0.theta.copy(); best, bf, hist = theta.copy(), -np.inf, []
    for it in range(iters):
        eps = rng.standard_normal((pop, a0.dim)); fit = np.zeros(2 * pop)
        for i in range(pop):
            for j, sgn in enumerate((+1, -1)):
                a = attacker_cls(**akw, theta=theta + sgn * sigma * eps[i]); fit[2 * i + j] = objective(a)
                if fit[2 * i + j] > bf: bf, best = fit[2 * i + j], a.theta.copy()
        r = fit.argsort().argsort().astype(float); r = (r / (len(r) - 1) - 0.5)
        g = sum((r[2 * i] - r[2 * i + 1]) * eps[i] for i in range(pop)) / (2 * pop * sigma)
        theta = theta + lr * g
        hist.append({"iter": it, "best_so_far": float(bf), "mean_fit": float(fit.mean())})
        if on_iteration is not None:
            on_iteration(hist[-1])
    return attacker_cls(**akw, theta=best), hist
