from pifsrl.refrule import choose_reference_kind, live_reference_kind

CAPS = [1.0, 0.6]

def test_infeasible_cheap_edf_never_beats_feasible_safe_uncontrolled():
    # --caps 1.0 on IEEE-69: edf_cap_1.0 violates (viol>0) but is cheaper than the projected safe_uncontrolled
    assert choose_reference_kind([1.0], {1.0: 829.1}, {1.0: 0.05}, 1194.1, 0.0) == "safe_uncontrolled"

def test_feasible_cheaper_edf_wins():
    assert choose_reference_kind(CAPS, {1.0: 900, 0.6: 700}, {1.0: 0.1, 0.6: 0.0}, 800, 0.0) == "edf_cap_0.6"

def test_feasible_safe_uncontrolled_wins_when_cheaper():
    assert choose_reference_kind(CAPS, {1.0: 900, 0.6: 700}, {1.0: 0.1, 0.6: 0.0}, 650, 0.0) == "safe_uncontrolled"

def test_fallback_to_edf_if_nothing_feasible():
    assert choose_reference_kind([1.0], {1.0: 829}, {1.0: 0.05}, 1194, 0.02) == "edf_cap_1.0"

def test_margin_none_keeps_reference_behind_qp():
    assert live_reference_kind("edf_cap_0.6") == "safe_edf_cap_0.6"
    assert live_reference_kind("safe_uncontrolled") == "safe_uncontrolled"
