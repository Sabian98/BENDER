"""M6 step 1: write 50 evenly spaced production C-alpha frames per construct and force field as PDB files.

  /Users/taseef/miniforge3/envs/openmpipi/bin/python -I extract_frames.py [--only ID ID ...] [--out DIR]

Trajectories only (no conf_prop files). The 63 primary SAXS constructs (those with a measured SASBDB profile) at their measured
conditions: CALVADOS-2 (c2_saxs_matched), MPIPI-Recharged (mr_saxs_matched), MPIPI-GG (gg_saxs_matched). The frames are every fourth of the
200 evenly spaced production frames used for the radius of gyration, with MPIPI-Recharged unwrapped as in matched_three_ff.py.
Output: <out>/<ff>/<traj_id>/f00.pdb ... f49.pdb (Angstrom, chain centered) and <out>/frames_manifest.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M2 = HERE.parent / "m2_matched"
sys.path.insert(0, str(M2))
import gg_matched_and_block_errors as g  # noqa: E402  (bender_common as g.bc, GG_ROOT, box_nm)
bc, CODE = g.bc, g.CODE
ROOT = Path("/Volumes/User Homes/Nu Project/BENDER-MT/jctc_runs/revision")
JOBS = pd.read_csv(HERE.parents[1] / "revision_runs/jobs/jobs_ready.tsv", sep="\t")
SETS = {"c2": ("calvados2", "c2_saxs_matched"), "mr": ("mpipi_recharged", "mr_saxs_matched"), "gg": ("mpipi_gg", "gg_saxs_matched")}
A3 = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
K = 50


def primary_ids():
    """All 77 benchmark constructs (63 primary and 14 without a UniProt mapping)."""
    return pd.read_csv(CODE / "data/saxs/recharged_vs_saxs.csv").traj_id.tolist()


def load(ff, row):
    fam, sname = SETS[ff]
    name, T = row["name"], int(row.temp_K)
    if ff == "gg":
        d = next(g.GG_ROOT.glob(f"*/{name}"))
        seq = bc.read_mpipi_sequence(str(d / "seq.dat"))
        xyz, _ = bc.load_mpipi(str(d / "traj.xtc"), n_res=len(seq), k=None)
        return xyz, seq
    d = ROOT / fam / sname / f"{T}K" / name
    xyz, seq, _ = bc.load_calvados(str(d / f"{name}.dcd"), str(d / "top.pdb"), k=None, production=True)
    if ff == "mr" and bc.max_bond(xyz) > 1.0:
        xyz = bc.unwrap_chain(xyz, g.box_nm(len(seq)))
    return xyz, seq


def write_ca(path, seq, xyz_A):
    xyz_A = xyz_A - xyz_A.mean(0)
    with open(path, "w") as f:
        for i, (aa, x) in enumerate(zip(seq, xyz_A), 1):
            f.write(f"ATOM  {i:5d}  CA  {A3[aa]:>3} A{i:4d}    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00           C\n")
        f.write("END\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--ff", nargs="*", default=list(SETS))
    ap.add_argument("--out", default="/private/tmp/claude-501/s/347483577582/scratchpad/m6_work")
    a = ap.parse_args()
    out = Path(a.out)
    ids = a.only or primary_ids()
    rows = []
    for ff in a.ff:
        fam, sname = SETS[ff]
        jobs = JOBS[JOBS.set == sname].set_index("name", drop=False)
        for tid in ids:
            try:
                xyz, seq = load(ff, jobs.loc[tid])
            except Exception as e:  # noqa: BLE001
                rows.append(dict(ff=ff, traj_id=tid, n_res=-1, n_frames=0, note=f"load failed: {type(e).__name__}: {e}"))
                print(ff, tid, "LOAD FAILED", e, flush=True)
                continue
            note = "broken chain;" if bc.max_bond(xyz) >= 0.5 else ""
            idx = bc.even_indices(len(xyz), 200)[::4][:K]
            d = out / ff / tid
            d.mkdir(parents=True, exist_ok=True)
            for k, i in enumerate(idx):
                write_ca(d / f"f{k:02d}.pdb", seq, 10.0 * xyz[i])
            rows.append(dict(ff=ff, traj_id=tid, n_res=len(seq), n_frames=len(idx), note=note))
            print(ff, tid, len(seq), len(idx), note, flush=True)
    pd.DataFrame(rows).to_csv(out / f"frames_manifest_{'_'.join(a.ff)}{'_pilot' if a.only else ''}.csv", index=False)


if __name__ == "__main__":
    main()
