"""Check that PULCHRA + FoXS reproduce the SAXS profile of a known all-atom model from its C-alpha trace.

Run with:  /Users/taseef/miniforge3/envs/saxs/bin/python -I validate_pulchra.py
Steps: strip hydrogens from the reference model, keep only C-alpha atoms, rebuild with PULCHRA (default and
with C-alpha positions preserved), then compare coordinates and the FoXS profiles of reference and rebuilt models.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path("/Users/taseef/Downloads/Scripts/Nu Project/BENDER_JCTC/revision_analysis/m6_saxs")
VAL = HERE / "val"
PULCHRA = "/Users/taseef/Downloads/Scripts/pulchra_bin/pulchra"
FOXS = "/Users/taseef/miniforge3/envs/saxs/bin/foxs"
REF_SRC = Path("/Users/taseef/src/finches/demo/docs_demo/ADBD1.pdb")


def read_atoms(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ATOM"):
            rows.append((line[12:16].strip(), line[17:20].strip(), int(line[22:26]), np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]), line[76:78].strip() or line[12:16].strip()[0]))
    return rows


def kabsch_rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def rg(x):
    return float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))


def write_pdb(atoms, path):
    with open(path, "w") as f:
        for i, (name, res, num, xyz, el) in enumerate(atoms, 1):
            nm = f" {name:<3}" if len(name) < 4 else name
            f.write(f"ATOM  {i:5d} {nm} {res:>3} A{num:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2}\n")
        f.write("END\n")


def foxs_profile(pdb):
    subprocess.run([FOXS, str(pdb)], cwd=VAL, check=True, capture_output=True)
    d = np.loadtxt(str(pdb) + ".dat", comments="#")
    return d[:, 0], d[:, 1]


def main():
    VAL.mkdir(exist_ok=True)
    ref = [a for a in read_atoms(REF_SRC) if a[4] != "H" and not a[0].startswith("H")]
    write_pdb(ref, VAL / "ref.pdb")
    ca = [a for a in ref if a[0] == "CA"]
    write_pdb(ca, VAL / "ca.pdb")
    ca_xyz = np.array([a[3] for a in ca])
    print(f"reference: {len(ref)} heavy atoms, {len(ca)} residues, Rg(CA) = {rg(ca_xyz):.2f} A")
    q, i_ref = foxs_profile(VAL / "ref.pdb")
    for tag, opts in (("default", []), ("keepCA", ["-c"])):
        src = VAL / f"ca_{tag}.pdb"
        write_pdb(ca, src)
        subprocess.run([PULCHRA, *opts, str(src)], check=True, capture_output=True)
        out = VAL / f"ca_{tag}.rebuilt.pdb"
        rb = [a for a in read_atoms(out) if not a[0].startswith("H")]
        write_pdb(rb, VAL / f"rb_{tag}.pdb")
        key = {(a[2], a[0]): a[3] for a in ref}
        common = [(key[(a[2], a[0])], a[3]) for a in rb if (a[2], a[0]) in key]
        r_ca = np.array([a[3] for a in rb if a[0] == "CA"])
        heavy = kabsch_rmsd(np.array([c[0] for c in common]), np.array([c[1] for c in common]))
        bb = [(key[(a[2], a[0])], a[3]) for a in rb if a[0] in ("N", "CA", "C", "O") and (a[2], a[0]) in key]
        bbr = kabsch_rmsd(np.array([c[0] for c in bb]), np.array([c[1] for c in bb]))
        q2, i_rb = foxs_profile(VAL / f"rb_{tag}.pdb")
        m = (q > 0.0) & (q <= 0.3)
        rel = 100 * np.abs(i_rb[m] / i_rb[m][0] - i_ref[m] / i_ref[m][0]) / (i_ref[m] / i_ref[m][0])
        print(f"[{tag}] atoms rebuilt {len(rb)} of {len(ref)} | Rg(CA) {rg(r_ca):.2f} A | CA shift RMSD {kabsch_rmsd(ca_xyz, r_ca):.2f} A | "
              f"backbone RMSD {bbr:.2f} A | heavy-atom RMSD {heavy:.2f} A | profile q<=0.3: mean |dI/I| {rel.mean():.2f}% max {rel.max():.2f}%")
    print("reference profile points:", len(q), "q max", q.max())


if __name__ == "__main__":
    sys.exit(main())
