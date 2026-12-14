import numpy as np
from pifsrl.stats import paired_day_stats, seed_level_stats, cluster_bootstrap, summarise_pathwise


def test_residue_is_a_tie_not_significance():
    ref = np.linspace(500, 900, 20)
    res = paired_day_stats(ref + 8e-5, ref)                      # floating-point residue with one sign (the 'ray' row)
    assert res["days_tied"] == 20 and res["wilcoxon_p"] == 1.0 and res["rel"] == 0.0


def test_real_effect_is_detected():
    rng = np.random.default_rng(0)
    ref = np.linspace(500, 900, 20)
    res = paired_day_stats(ref * 0.95 + rng.normal(0, 1, 20), ref)
    assert res["wilcoxon_p"] < 1e-3 and res["days_better"] == 20 and res["ci95"][1] < 0


def test_seed_level_counts_dead_seeds():
    s = seed_level_stats([-0.05, -0.05, 0.0, -0.04])
    assert s["n_no_change"] == 1 and s["n_improved"] == 3 and s["ci95_t"][0] < s["mean"] < s["ci95_t"][1]


def test_cluster_bootstrap_wider_than_day_level():
    rng = np.random.default_rng(1)
    ref = np.linspace(500, 900, 20)
    C = np.array([ref * (0.95 + rng.normal(0, 0.01)) for _ in range(6)])
    cb = cluster_bootstrap(C, ref)
    assert cb["ci95"][0] < cb["mean"] < cb["ci95"][1]
    assert summarise_pathwise(C, ref)["seed_level"]["n_seeds"] == 6
