"""Unit tests for the MPC baselines (pure LP; no environment needed) and the departure-noise model."""
import numpy as np
from pifsrl.mpc import solve_window, DepNoise, run_lengths

S, DT = 1000.0, 0.25


def _base(T=8, K=1, **kw):
    d = dict(price=np.array([0.1, 0.1, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1][:T]), G=np.zeros((T, 1, K)), h=np.full((T, 1), 1e6), rate=np.full(K, 7 / S), soc=np.full(K, 0.2),
             tgt=np.full(K, 0.5), cap_kwh=np.full(K, 40.0), rl_obs=np.full(K, T), H=T, s_base_kw=S, dt=DT, eta=0.95, soc_max=1.0, c_unmet=2.0, demand_charge=0.0, peak_kw_running=0.0)
    d.update(kw); return d


def test_full_horizon_meets_target_and_prefers_cheap_steps():
    P, info = solve_window(**_base()); assert info["status"] == "optimal"
    kwh = P.sum() * S * DT * 0.95
    assert abs(kwh - 12.0) < 1e-3                                  # exactly the 12 kWh needed, no unmet
    assert P[0, 0] > 0 and P[1, 0] > 0 and P[6, 0] > 0 and P[7, 0] > 0      # all cheap steps used first


def test_network_row_is_respected():
    G = np.ones((8, 1, 1)); h = np.full((8, 1), 3 / S)
    P, _ = solve_window(**_base(G=G, h=h)); assert P.max() * S <= 3.0 + 1e-6


def test_peak_is_shaved_when_demand_charge_is_on():
    kw = _base(K=2, price=np.full(8, 0.2), demand_charge=1.5, rate=np.full(2, 7 / S)); P, _ = solve_window(**kw)
    tot = P.sum(1) * S; assert tot.max() - tot.min() < 1e-3         # flat profile = minimal peak


def test_myopic_charges_when_deadline_forces_it_and_defers_otherwise():
    # plenty of time + cheaper later -> do not charge now; two steps left -> must charge now
    kw = _base(price=np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]), H=1, soc=np.array([0.45]))
    P, _ = solve_window(**kw); assert P[0, 0] < 1e-9
    kw = _base(price=np.array([0.5, 0.5] + [0.1] * 6), H=1, rl_obs=np.array([2])); P, _ = solve_window(**kw); assert P[0, 0] > 0


def test_unreachable_target_is_penalised_not_infeasible():
    kw = _base(rl_obs=np.array([1]), H=8, tgt=np.array([0.95])); P, info = solve_window(**kw); assert info["status"] == "optimal" and abs(P[0, 0] - 7 / S) < 1e-9


def test_dep_noise_is_deterministic_and_zero_sigma_is_zero():
    a, b = DepNoise(2.0, 5), DepNoise(2.0, 5); assert a.offset(3, 10) == b.offset(3, 10)
    assert all(DepNoise(0.0, 1).offset(k, t) == 0 for k in range(3) for t in range(5))
    occ = np.zeros((6, 2), bool); occ[1:5, 0] = True; sid = np.where(occ, 7, -1)
    off = DepNoise(3.0, 1).table(dict(occ=occ, sid=sid)); assert len(set(off[1:5, 0])) == 1 and (off[~occ] == 0).all()
    assert list(run_lengths(occ, sid)[:, 0]) == [0, 4, 3, 2, 1, 0]


def test_peak_floor_stops_myopic_deferral_under_demand_charge():
    # without the floor a 1-step window refuses to charge (any kW is a new peak); with a floor equal to the deadline-feasible budget it charges at the cheapest hour
    kw = _base(price=np.array([0.1] + [0.5] * 7), H=1, demand_charge=1.5, soc=np.array([0.45]))
    P0, _ = solve_window(**kw); P1, _ = solve_window(peak_floor_kw=7.0, **kw)
    assert P0[0, 0] < 1e-9 and P1[0, 0] > 0
