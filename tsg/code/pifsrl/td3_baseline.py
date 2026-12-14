"""Plain TD3 baseline for the end-to-end comparison.

`train_td3` trains the repository's TD3 (twin critics, delayed actor, target smoothing; model-based term disabled) WITHOUT any safety layer: the actor's
tanh output is scaled to the action box and sent to the environment, and constraint violations enter only through the soft penalty
`c_violation * (v_violation + s_violation)` in the reward (the standard 'safe RL by penalty' arm).  `TD3Live` runs the trained actor inside the same
live environment/day loop as every other method, so the same exact-AC solve counts its violations.  Evaluate it twice:
    raw      (project=False)  -> how many violations occur WITHOUT a safety layer
    + QP     (project=True)   -> the same actor behind the exact projection used by the other methods
Checkpoint selection uses TRAIN days only (never the test days).
"""
from __future__ import annotations

import copy

import numpy as np

from .agents.safe_td3 import TD3Config
from .agents.trainer import TrainConfig, train_site, _make_ctx
from .models.world_model import WMConfig


def train_td3(env_cfg, train_dates, episodes=60, warmup=5, seed=0, device="cpu", expl_noise=0.25):
    td3 = TD3Config(use_qp=False, use_tightening=False, lambda_mb=0.0, expl_noise=expl_noise)      # lambda_mb=0: model-free TD3 (no differentiable-model term)
    val = list(train_dates[: min(3, len(train_dates))])
    tr = TrainConfig(episodes=episodes, warmup_episodes=min(warmup, max(episodes - 1, 0)), soft_penalty=True, seed=seed, device=device, train_dates=list(train_dates),
                     val_dates=val, test_dates=val, eval_every=max(1, episodes // 4), eval_episodes=len(val), final_test_episodes=0, keep_best=True, log_every=10 ** 6)
    res = train_site(env_cfg, td3, WMConfig(), tr, verbose=False)
    agent = res["agent"]
    if res.get("best_state") is not None:
        agent.load_state_dict(res["best_state"])
    hist = res["history"]
    info = {"episodes": episodes, "wall_s": round(res["wall_s"], 1), "best_ep": res["best_ep"],
            "train_cost_first": float(hist[0]["total_cost"]), "train_cost_last": float(hist[-1]["total_cost"]),
            "train_violation_last": float(hist[-1]["v_viol"] + hist[-1]["s_viol"]), "train_violation_mean": float(np.mean([h["v_viol"] + h["s_viol"] for h in hist]))}
    return agent, info


class TD3Live:
    """Deterministic TD3 actor evaluated inside the live env; returns the physical (p.u.) action (box-scaled, NOT projected)."""

    def __init__(self, env, agent):
        self.env, self.agent = env, agent

    def __call__(self):
        obs = self.env._obs()
        _, _, ctx_t = _make_ctx(self.env)
        _, a_phys = self.agent.act(obs, ctx_t, noise=0.0, deterministic=True)
        return a_phys
