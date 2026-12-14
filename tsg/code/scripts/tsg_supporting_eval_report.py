"""Read-only checks for the journal's learned and MPC baseline comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/study_new"
VARIANTS = ("fixed0.3", "fixed3.0", "fixed30.0", "dual")
BOOT_DRAWS = 20000
BOOT_SEED = 20261109


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def learned(data):
    return [data["pathwise"][f"seed{seed}"]["qp"] for seed in range(10)]


def day_cost(rows, episodes):
    costs = np.asarray([row["per_day"] for row in rows], dtype=float)
    if costs.shape != (len(rows), episodes) or not np.isfinite(costs).all():
        raise ValueError("Expected a complete finite per-episode cost matrix")
    return costs.mean(axis=0)


def paired(ours, baseline, draws, tail):
    rel = ours.mean() / baseline.mean() - 1
    boot = ours[draws].mean(axis=1) / baseline[draws].mean(axis=1) - 1
    return {
        "difference_usd_per_episode": float((ours - baseline).mean()),
        "difference_pct": 100 * float(rel),
        "bootstrap_interval_pct": (100 * np.quantile(boot, [tail, 1 - tail])).tolist(),
    }


def report_lagrangian():
    paths = sorted((STUDY / "matched").glob("e2e_*_random_matched.json"))
    # Allocate the error rate across all four worlds and all four variants.
    tail = 0.05 / (2 * len(paths) * len(VARIANTS))
    report = []
    for path in paths:
        data = read(path)
        n = len(data["test_days"])
        draws = np.random.default_rng(BOOT_SEED).integers(0, n, (BOOT_DRAWS, n))
        ours = day_cost(learned(data), n)
        baseline = data["baselines"]["lagrangian_penalty"]
        variants = {}
        for variant in VARIANTS:
            rows = [baseline[f"{variant}_seed{seed}"]["then_qp"] for seed in range(10)]
            variants[variant] = paired(ours, day_cost(rows, n), draws, tail)
        report.append({"source": str(path.relative_to(ROOT)), "episodes": n,
                       "policy_seeds_per_learned_method": list(range(10)), "variants": variants})
    return {"bootstrap_seed": BOOT_SEED, "bootstrap_draws": BOOT_DRAWS,
            "per_interval_tail": tail, "family": report}


def report_mpc(path):
    data = read(path)
    nominal = read(STUDY / "review_pack/mpc_ieee69_caltech_random.json")
    prior = read(STUDY / "review_pack/depnoise_ieee69_caltech_s4.json")
    for archived in (nominal, prior):
        for key in ("train_days", "test_days"):
            if data[key] != archived[key]:
                raise ValueError(f"Run and archived {key} do not match")
    n = len(data["test_days"])
    draws = np.random.default_rng(BOOT_SEED).integers(0, n, (BOOT_DRAWS, n))
    rows = learned(data)
    ours = day_cost(rows, n)
    comparators = {"reference": data["reference"], "full_mpc": data["mpc"]["full"]}
    nominal_ours = day_cost(learned(nominal), n)
    nominal_mpc = day_cost([nominal["mpc"]["full"]], n)
    noisy_mpc = day_cost([comparators["full_mpc"]], n)
    gap_change = (ours - noisy_mpc) - (nominal_ours - nominal_mpc)
    return {
        "source": str(path),
        "episodes": n,
        "policy_seeds": list(range(10)),
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_draws": BOOT_DRAWS,
        "learned": {"cost_usd_per_episode": float(ours.mean()),
                    "served_fraction": float(np.mean([r["served"] for r in rows])),
                    "ac_violations_by_policy": [r["viol"] for r in rows]},
        "comparators": {
            name: {"cost_usd_per_episode": row["mean"], "served_fraction": row["served"],
                   "ac_violations": row["viol"],
                   "learned_vs_baseline": paired(ours, day_cost([row], n), draws, 0.025)}
            for name, row in comparators.items()
        },
        "full_mpc_lp_solves": comparators["full_mpc"]["lp_solves"],
        "full_mpc_lp_failures": comparators["full_mpc"]["lp_failures"],
        "archived_nominal_learned_vs_full_mpc": paired(nominal_ours, nominal_mpc, draws, 0.025),
        "noisy_minus_nominal_learned_mpc_cost_gap": {
            "mean_usd_per_episode": float(gap_change.mean()),
            "bootstrap_interval_usd": np.quantile(gap_change[draws].mean(axis=1),
                                                  [0.025, 0.975]).tolist(),
        },
        "archived_same_noise_max_abs_cost_delta_usd": {
            "learned_episode_mean": float(np.max(np.abs(ours - day_cost(learned(prior), n)))),
            "reference_episode": float(np.max(np.abs(
                day_cost([data["reference"]], n) - day_cost([prior["reference"]], n)))),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc", type=Path, help="Raw JSON from the full-MPC departure run")
    args = parser.parse_args()
    report = report_mpc(args.mpc) if args.mpc else report_lagrangian()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
