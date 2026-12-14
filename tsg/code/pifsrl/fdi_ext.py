"""Extra attack profiles for the DSN revision.

SoCOffsetAttack: a constant ADDITIVE offset c on the reported SoC from first contact (s_rep = clip(s + c*level)).  Because ACN replay starts every session at SoC 0, this
is also an offset of the dead-reckoning anchor of the estimation arm, so estimation cannot remove it; the energy-balance check z_t is unchanged by a constant offset.
"""
import numpy as np

from .fdi import FDIAttack


class SoCOffsetAttack(FDIAttack):
    def __init__(self, offset=0.05, scope="feeder", **kw):
        super().__init__(alpha_p=0.0, alpha_soc=1e-12, scope=scope, **kw)      # tiny alpha keeps `active` True; the real effect is the additive offset below
        self.offset = float(offset)

    def measure(self, t, soc, p_exo, q_exo):
        if t in self._cache:
            return self._cache[t]
        s, p, q, lvl = FDIAttack.measure(self, t, soc, p_exo, q_exo)
        if lvl > 0 and self.slot_mask.any():
            s = s.copy(); s[self.slot_mask] = np.clip(soc[self.slot_mask] + self.offset * lvl, 0.0, 1.0)
        self._cache[t] = (s, p, q, lvl)
        return self._cache[t]
