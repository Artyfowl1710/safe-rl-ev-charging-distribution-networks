"""dep_off is optional: zero offsets reproduce the baseline exactly; nonzero offsets change only the policy's observation (physics unchanged)."""
import torch
from tests.test_diffenv import _setup
from pifsrl.diffenv import extract_day, pad_batch, rollout_cost
from pifsrl.mpc import DepNoise


class _Tl(torch.nn.Module):
    """action depends on the remaining-dwell feature (index 5)"""
    def forward(self, feat, t): return (feat[:, :, 5] * 8.0).clamp(0, 1)


def test_dep_off():
    env, fbase = _setup()
    days = [extract_day(env, fbase, s) for s in (11, 12)]
    b = pad_batch(days); args = (env.cfg, env.s_base_kw, env.cfg.demand_charge, env.cfg.c_unmet)
    base = rollout_cost(b, _Tl(), *args)["total"]
    b0 = dict(b); b0["dep_off"] = torch.zeros(b["occ"].shape, dtype=torch.float64)
    assert torch.allclose(base, rollout_cost(b0, _Tl(), *args)["total"])
    b1 = dict(b); b1["dep_off"] = torch.as_tensor(__import__("numpy").stack([DepNoise(3.0, 5 + i).table(d) for i, d in enumerate(days)]), dtype=torch.float64)
    assert (b1["dep_off"] != 0).any()
    assert not torch.allclose(base, rollout_cost(b1, _Tl(), *args)["total"])
