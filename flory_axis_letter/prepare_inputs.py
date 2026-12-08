"""Build the per-sequence input table of the Flory-axis letter from the tables in data/.

The letter compares CALVADOS-2 and MPIPI-Recharged on the same sequences. Both exponents are the primary BENDER
estimator (bender_common.flory: root-mean-square distance per residue pair averaged per separation s, A0 s^nu fitted for
s >= 5, all production frames). This script takes the CALVADOS-2 exponent, its R^2 and Rg from
data/bender_bio/BENDER_BIO.csv (columns nu, nu_fit_r2, rg, written to nu_orig, nu_fit_r2, rg_orig), the MPIPI-Recharged
exponent and its R^2 from data/mpipi_recharged/recharged_300K_nu.csv (written to nu, nu_r2) and the other
MPIPI-Recharged properties from recharged_300K_features.csv, and marks the sequences whose fit reaches R^2 >= 0.99 in
each force field (nu_ok_cal, nu_ok_rech). The older pre-reanalysis CALVADOS-2 values (nu_orig in BENDER_BIO.csv) are
not used. Withdrawn rice
entries listed in data/flory_axis_letter/exclude_rice_japonica.txt are removed.

Usage: python prepare_inputs.py            writes <BENDER_OUT>/flory_axis_letter/bio.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, OUT  # noqa: E402

R2_MIN = 0.99


def main():
    cal = pd.read_csv(DATA / "bender_bio" / "BENDER_BIO.csv", low_memory=False)
    rch = pd.read_csv(DATA / "mpipi_recharged" / "recharged_300K_features.csv", low_memory=False)
    rnu = pd.read_csv(DATA / "mpipi_recharged" / "recharged_300K_nu.csv")[["UniProt_ID", "nu", "nu_r2"]]
    # primary CALVADOS-2 exponent and Rg (BENDER_BIO columns nu and rg) under the names the analyses use
    cal = cal.drop(columns=["nu_orig", "rg_orig"]).assign(nu_orig=cal["nu"], rg_orig=cal["rg"])
    # Ensemble columns that both tables share (nu, rg, A0, contact-network properties) take the MPIPI-Recharged
    # values; the CALVADOS-2 values stay in the *_orig columns and nu_fit_r2.
    cal = cal.drop(columns=[c for c in rch.columns if c in cal.columns and c != "UniProt_ID"])
    bio = cal.merge(rch, on="UniProt_ID", how="left", validate="one_to_one")
    # MPIPI-Recharged exponent and R^2 from the canonical table (all production frames, as for CALVADOS-2)
    bio = bio.drop(columns=["nu", "nu_r2"]).merge(rnu, on="UniProt_ID", how="left", validate="one_to_one")
    # Rice (Oryza sativa subsp. japonica) entries that UniProt has deleted and that share no 20-residue segment with the
    # current rice reference proteome (analysis/rice_ref_match.py) are no longer rice gene models and are left out.
    excl = set((DATA / "flory_axis_letter" / "exclude_rice_japonica.txt").read_text().split())
    n0 = len(bio); bio = bio[~bio.UniProt_ID.isin(excl)]
    print(f"left out {n0 - len(bio):,} withdrawn rice entries (exclude_rice_japonica.txt)")
    bio = bio.assign(nu_ok_cal=bio["nu_fit_r2"] >= R2_MIN, nu_ok_rech=bio["nu_r2"] >= R2_MIN,
                     label_source="Mpipi-Recharged 300K")
    out = OUT / "flory_axis_letter"
    out.mkdir(parents=True, exist_ok=True)
    bio.to_csv(out / "bio.csv", index=False)
    both = (bio.nu_ok_cal & bio.nu_ok_rech).sum()
    print(f"wrote {out / 'bio.csv'}: {len(bio):,} sequences, {both:,} pass the fit in both force fields")


if __name__ == "__main__":
    main()
