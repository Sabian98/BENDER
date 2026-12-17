"""FoXS partial-profile helpers (IMP 2.25.0, conda env `saxs`).

A FoXS profile is a sum of partial profiles weighted by the excluded-volume factor c1 and the hydration-shell
contrast c2, so an ensemble average is the average of the partial profiles, and (c1, c2) are then chosen once
for the whole ensemble (as MultiFoXS does). q is in 1/Angstrom throughout.
"""
import numpy as np
import IMP
import IMP.atom
import IMP.core
import IMP.saxs

QMIN, QMAX, DQ = 0.0, 0.5, 0.005
_FT = IMP.saxs.get_default_form_factor_table()


def partial_profile(pdb):
    """Partial profiles of one all-atom model (heavy atoms, with the solvent accessible surface for the hydration layer)."""
    m = IMP.Model()
    mp = IMP.atom.read_pdb(str(pdb), m, IMP.atom.NonWaterNonHydrogenPDBSelector())
    parts = IMP.atom.get_by_type(mp, IMP.atom.ATOM_TYPE)
    surf = IMP.saxs.SolventAccessibleSurface().get_solvent_accessibility(IMP.core.XYZRs(parts))
    p = IMP.saxs.Profile(QMIN, QMAX, DQ)
    p.calculate_profile_partial(parts, surf, IMP.saxs.HEAVY_ATOMS)
    return p


def average_partials(profiles):
    """Equal-weight average of partial profiles."""
    avg = IMP.saxs.Profile(QMIN, QMAX, DQ)
    w = 1.0 / len(profiles)
    for p in profiles:
        avg.add_partial_profiles(p, w)
    return avg


def curve(p, c1, c2):
    """I(q) of a partial-profile object for given c1, c2 (the object keeps its partials)."""
    p.sum_partial_profiles(c1, c2)
    q = np.array([p.get_q(i) for i in range(p.size())])
    i = np.array([p.get_intensity(i) for i in range(p.size())])
    return q, i
