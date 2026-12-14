import numpy as np
from pifsrl.physics.feeder import FEEDERS, ieee69
from pifsrl.physics.powerflow import solve_bfs
from pifsrl.calib import JointACI


def test_ieee69_topology_and_basecase():
    f = ieee69()
    assert f.n_branch == 68 and "ieee69" in FEEDERS
    p, q = f.p_load, f.q_load
    assert abs(p.sum() * 1.0 - 3.80) < 0.02 and abs(q.sum() * 1.0 - 2.69) < 0.02
    v = solve_bfs(f, -p, -q, v0=1.0).v[0]
    assert abs(v.min() - 0.9092) < 2e-3 and int(np.argmin(v)) + 2 == 65


def test_joint_aci_bound_and_update():
    aci = JointACI(0.1, 0.05, 100, np.abs(np.random.default_rng(0).normal(size=200)) * .01, np.abs(np.random.default_rng(1).normal(size=200)) * .01)
    for _ in range(300): aci.update(0.0, 0.0)
    s = aci.stats()
    assert s["T"] == 300 and s["miss_any"] == 0.0 and s["bound_joint"] > 0.1
