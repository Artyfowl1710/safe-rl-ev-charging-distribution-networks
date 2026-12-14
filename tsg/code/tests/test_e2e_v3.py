"""v3 fixes: inward clamp keeps gradients alive on the boundary, step-level certificate audit, stats ties."""
import numpy as np, torch
from pifsrl.diffenv import clamp_inward
from pifsrl.calib import audit_certificate
from pifsrl.stats import paired_day_stats


def test_inward_clamp_gradients():
    x = torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5], dtype=torch.float64, requires_grad=True)
    # loss decreases with x (g = -1): descent pushes x UP.  Above the box the descent moves further away -> zero; below the box it moves back -> pass.
    (-clamp_inward(x).sum()).backward()
    assert x.grad.tolist() == [-1.0, -1.0, -1.0, -1.0, 0.0]
    y = torch.tensor([-0.5, 0.5, 1.5], dtype=torch.float64, requires_grad=True)
    clamp_inward(y).sum().backward()          # g = +1: descent pushes x DOWN: above the box it moves back -> pass, below -> zero
    assert y.grad.tolist() == [0.0, 1.0, 1.0]


def test_audit_counts_counterexamples():
    n = 6
    rec = dict(viol_step=np.array([1, 0, 1, 0, 0, 0.]), viol_mag=np.array([1e-3, 0, 1e-3, 0, 0, 0.]), infeas_step=np.zeros(n), infeas_idle_step=np.zeros(n),
               sv=np.array([0.0, 0, 0.5, 0, 0, 0]), ss=np.zeros(n), tv=np.full(n, 0.1), ts=np.full(n, 0.1))
    a = audit_certificate(rec)
    assert a["counterexamples"] == 1          # step 0: violation, executed action satisfied tightened rows, yet no conformal miss
    rec["infeas_step"][0] = 1.0                # explained by infeasibility -> no longer a counterexample
    assert audit_certificate(rec)["counterexamples"] == 0


def test_ties_are_not_significant():
    ref = np.array([10., 11, 12, 13]); s = paired_day_stats(ref, ref.copy(), ref)
    assert not (s.get("wilcoxon_p", 1.0) < 0.05)
