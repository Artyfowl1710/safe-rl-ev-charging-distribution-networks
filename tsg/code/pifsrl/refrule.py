"""Selection of the violation-free reference rule (pure functions, unit-tested)."""
from typing import Dict, Sequence


def choose_reference_kind(caps: Sequence[float], cap_cost: Dict[float, float], cap_viol: Dict[float, float],
                          unc_cost: float, unc_viol: float, tol: float = 1e-6) -> str:
    """Return 'safe_uncontrolled' or 'edf_cap_<c>'.
    Only FEASIBLE rules compete on cost: an unprojected edf cap that violates constraints must never beat a feasible
    safe_uncontrolled simply because it is cheaper (regression: --caps 1.0 on IEEE-69 used to select edf_cap_1.0)."""
    feas = [c for c in caps if cap_viol[c] <= tol]
    bestc = min(feas or list(caps), key=lambda c: cap_cost[c])
    unc_ok = unc_viol <= tol
    if unc_ok and (not feas or unc_cost < cap_cost[bestc]):
        return "safe_uncontrolled"
    return f"edf_cap_{bestc}"


def live_reference_kind(ref_kind: str) -> str:
    """The deployed reference is ALWAYS evaluated behind the deployment QP (also with --margin none)."""
    return ref_kind if ref_kind.startswith("safe_") else "safe_" + ref_kind
