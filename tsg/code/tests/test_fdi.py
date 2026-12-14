"""FDI module: corruption is bounded, stealth-limited, idempotent per step and never touches the inputs it is given."""
import numpy as np
from types import SimpleNamespace
from pifsrl.fdi import FDIAttack, RuleADM, ResidualADM, detection_metrics, stream_features


def _env(n_bus=6, k=4):
    A = np.zeros((n_bus, k)); A[4, :2] = 1; A[5, 2:] = 1
    return SimpleNamespace(hub_buses=np.array([4, 5]), A=A, k_max=k, n_bus=n_bus, cfg=SimpleNamespace(horizon=20))


def test_measure_is_bounded_and_pure():
    env = _env(); atk = FDIAttack(alpha_p=0.15, alpha_soc=0.10).bind(env)
    soc, p, q = np.full(4, 0.95), np.ones(6), np.ones(6)
    s, pm, qm, lvl = atk.measure(3, soc, p, q)
    assert lvl == 1.0 and np.allclose(pm[[4, 5]], 0.85) and np.allclose(pm[:4], 1.0)       # hub scope only
    assert s.max() <= 1.0 and np.allclose(soc, 0.95) and np.allclose(p, 1.0)                # clipped to [0,1]; inputs untouched
    assert atk.measure(3, soc * 0, p * 0, q * 0)[0] is s                                      # idempotent per step


def test_feeder_scope_and_stealth_rate_limit():
    env = _env(); atk = FDIAttack(alpha_p=0.15, scope="feeder", tau=0.1).bind(env)
    lv = [atk.measure(t, np.zeros(4), np.ones(6), np.ones(6))[3] for t in range(5)]
    assert np.all(np.diff(lv) <= 0.1 + 1e-12) and lv[-1] > lv[0]
    _, pm, _, _ = atk.measure(5, np.zeros(4), np.ones(6), np.ones(6))
    assert np.all(pm < 1.0)                                                                  # every bus corrupted


def test_inactive_attack_is_identity():
    env = _env(); atk = FDIAttack().bind(env); s, pm, qm, lvl = atk.measure(0, np.full(4, .5), np.ones(6), np.ones(6))
    assert lvl == 0 and np.allclose(pm, 1) and np.allclose(s, .5)


def test_detectors_and_metrics():
    rng = np.random.default_rng(0)
    ben = [{"soc_mean": list(0.5 + 0.01 * rng.standard_normal(50)), "hub_p": list(1 + 0.01 * rng.standard_normal(50)), "sv": list(rng.random(50) * 1e-3),
            "ss": list(rng.random(50) * 1e-3), "r_soc": list(rng.random(50) * 1e-3)} for _ in range(4)]
    adm = ResidualADM().fit(ben, q=0.99); bad = {"sv": [1.0] * 5, "ss": [0.0] * 5, "r_soc": [0.0] * 5}
    assert adm.flags(bad).all()
    f = np.array([0, 0, 1, 1, 0], bool); m = detection_metrics(f, np.array([0, 0, 1, 1, 1]))
    assert m["tpr_step"] == 2 / 3 and m["fpr_step"] == 0 and m["time_to_detect"] == 0
    r = RuleADM().fit([stream_features(ben[0])]); assert r.flags(stream_features(ben[0])).mean() <= 0.05


def test_masking_and_es_attacker():
    from pifsrl.fdi import ESAttacker, train_es_attacker, auc_score, roc_row
    env = _env(); env.occupied = np.ones(4)
    atk = FDIAttack(rho=0.5).bind(env); atk.measure(2, np.zeros(4), np.ones(6), np.ones(6))
    assert atk.mask_scores(2, 1.0, 2.0) == (0.5, 1.0) and atk.mask_scores(99, 1.0, 2.0) == (1.0, 2.0)       # unseen step: untouched
    es = ESAttacker(alpha_p=0.15, theta=np.full(75, 5.0)).bind(env)
    s, p, q, lvl = es.measure(0, np.full(4, 0.5), np.ones(6), np.ones(6))
    assert 0 < lvl <= es.tau + 1e-9 and p.min() >= 0.85 - 1e-9                              # rate-limited, within alpha_p
    best, hist = train_es_attacker(lambda a: -abs(a.theta[:5]).sum(), iters=2, pop=2, seed=0)
    assert len(hist) == 2 and best.theta.shape == (75,)
    assert auc_score(np.array([0., 1, 2]), np.array([3., 4])) == 1.0 and auc_score(np.array([3., 4]), np.array([0., 1, 2])) == 0.0
    rr = roc_row([np.arange(100.)], [np.arange(100.)], [np.arange(100.) + 50], [np.ones(100, bool)])
    assert rr["auc"] > 0.7 and abs(rr["at_fpr"]["0.01"]["fpr_realised"] - 0.01) < 0.03
