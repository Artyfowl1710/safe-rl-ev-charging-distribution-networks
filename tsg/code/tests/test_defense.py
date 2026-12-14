"""Unit tests for pifsrl.defense.DefendedChannel on a stub environment (no world build)."""
import numpy as np
from types import SimpleNamespace

from pifsrl.defense import DefendedChannel
from pifsrl.fdi import FDIAttack


class StubEnv:
    """Two slots, one bus group; the minimum surface DefendedChannel / FDIAttack touch."""
    def __init__(self):
        self.cfg = SimpleNamespace(eta_ch=0.95, eta_curv=0.0, dt_h=0.25, horizon=8)
        self.s_base_kw = 1000.0
        self.k_max = 2
        self.t = 0
        self.soc = np.array([0.0, 0.0])
        self.occupied = np.array([1.0, 1.0])
        self.slot_sess = [object(), object()]
        self.p_exo = -np.ones((8, 3)) * 0.1          # loads are NEGATIVE injections (the bug fixed in defense.py)
        self.q_exo = np.zeros((8, 3))
        self._p_cmd = None
        self.A = np.ones((3, 2))                   # bus-by-slot incidence used for the metered EV sum

    def _slot_arrays(self):
        return None, np.array([50.0, 50.0]), None, None

    def action_bounds(self):
        return -np.ones(2), np.ones(2)

    def split_action(self, a):
        return a, np.zeros_like(a)

    def step(self, a):
        self.t += 1
        return None


def stub_attack(f_soc=1.0, f_p=1.0):
    return SimpleNamespace(measure=lambda t, soc, p, q: (np.clip(soc * f_soc, 0, 1), p * f_p, q.copy(), 1.0 if (f_soc != 1.0 or f_p != 1.0) else 0.0),
                           bind=lambda e: None, reset=lambda: None, mask_scores=lambda t, a, b: (a, b), active=True)


def make(att=None, **kw):
    env = StubEnv()
    ch = DefendedChannel(None, **kw)
    ch.inner = att if att is not None else stub_attack()
    ch.reset(); ch._env = env; ch._install_hook(env)
    return env, ch


def test_soc_dead_reckoning_ignores_reported_growth():
    env, ch = make(stub_attack(f_soc=1.10), demand=False)
    cap_pu_h = 50.0 / 1000.0
    est, true = [], []
    for t in range(4):
        env.t = t
        s_, _, _, _ = ch.measure(t, env.soc.copy(), env.p_exo[t].copy(), env.q_exo[t].copy())
        est.append(s_.copy()); true.append(env.soc.copy())
        env.step(np.array([0.01, 0.01]))                                      # executed power: 0.01 pu on both slots
        env.soc = np.clip(env.soc + 0.95 * 0.01 * 0.25 / cap_pu_h, 0, 1)      # truth follows the metered energy
    assert est[0][0] == 0.0 and 0.0 < est[1][0] < 0.5
    # the estimate tracks truth (no 10% inflation) until saturation; a reported-SoC controller would see 1.1x
    assert np.allclose(est[2], true[2], atol=1e-9)                              # est == truth although the attacker reports 1.1x


def test_demand_estimator_converges_and_corrects_negative_injections():
    env, ch = make(stub_attack(f_p=0.85), soc=False)
    #                                         # a 15% under-report
    last = None
    for t in range(8):
        env.t = t
        _, p, _, _ = ch.measure(t, env.soc.copy(), env.p_exo[t].copy(), env.q_exo[t].copy()); last = p
    assert abs(ch._a_hat - 0.15) < 0.01                                   # converged to the true under-report
    assert np.allclose(last, env.p_exo[7], rtol=0.02)                    # corrected demand ~ true demand (not 15% low)
    assert ch._a_hat >= 0.0


def test_benign_defence_is_near_identity_on_demand():
    env, ch = make(None, soc=False)
    for t in range(8):
        _, p, _, _ = ch.measure(t, env.soc.copy(), env.p_exo[t].copy(), env.q_exo[t].copy())
        assert np.allclose(p, env.p_exo[t])
    assert ch._a_hat == 0.0
