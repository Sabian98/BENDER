"""M6 step 2: back-map the C-alpha frames with PULCHRA, compute FoXS profiles (hydration shell and displaced solvent), compare with SASBDB.

  /Users/taseef/miniforge3/envs/saxs/bin/python -I backmap_fit.py [--work DIR] [--out DIR] [--only ID ...] [--ff c2 mr gg] [--procs 8]

For every construct and force field, the 50 frames from extract_frames.py are rebuilt as all-atom models (PULCHRA 3.x, C-alpha positions kept),
the FoXS partial profiles of the heavy atoms are averaged over the frames, and the ensemble is compared with the measured profile on the range of
the earlier bead-level analysis (data minimum to 0.25 1/A), with a free scale c and flat background b by weighted least squares
(reduced chi-squared with N-2 degrees of freedom, N-4 once c1 and c2 are fitted). Three curves per run:
  chi2_debye  bead-level Debye curve of the same C-alpha frames, unit form factors (no atomic detail, no solvent)
  chi2_fx0    FoXS, c1 = 1 and c2 = 0 (excluded volume of the atoms, no hydration-shell contrast)
  chi2_fit    FoXS with c1 in [0.95, 1.05] and c2 in [-0.5, 2.0] chosen for the ensemble (FoXS defaults)
chi2_*_2pct repeat these with an error floor of 2% of I added in quadrature. Results are appended to <out>/m6_runs.csv.
"""
import argparse
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import foxs_tools as ft  # noqa: E402

PULCHRA = "/Users/taseef/Downloads/Scripts/pulchra_bin/pulchra"
PROFILES = Path("/Volumes/User Homes/Nu Project/BENDER-BIO/Analysis/sasbdb_profiles")          # 63 profiles (<id>.dat, manifest.tsv)
PROFILES_NEW = Path("/Users/taseef/Downloads/Scripts/Nu Project/BENDER-code/data/saxs/sasbdb")   # 14 more, fetched 2026-12-16 (manifest.tsv)
BENCH = Path("/Users/taseef/Downloads/Scripts/Nu Project/BENDER-code/data/saxs/recharged_vs_saxs.csv")
QMAX_FIT = 0.25
C1S, C2S = np.linspace(0.95, 1.05, 11), np.linspace(-0.5, 2.0, 26)


def read_dat(path):
    """Numeric rows with two or three columns (q, I, sigma); sigma is NaN for two-column files. Header and text lines are skipped."""
    rows = []
    for line in open(path, errors="ignore"):
        p = re.split(r"[,\s;]+", line.strip())
        try:
            v = [float(x) for x in p if x]
        except ValueError:
            continue
        if len(v) >= 2:
            rows.append((v + [np.nan, np.nan])[:3] if len(v) == 2 else v[:3])
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2]


def manifest():
    m = pd.read_csv(PROFILES / "manifest.tsv", sep="\t").assign(path=lambda d: [str(PROFILES / f"{i}.dat") for i in d.sasbdb_id])
    n = pd.read_csv(PROFILES_NEW / "manifest.tsv", sep="\t")
    n["path"] = [str(PROFILES_NEW / u.rsplit("/", 1)[1]) for u in n.url]
    return pd.concat([m[["sasbdb_id", "angular_unit", "path"]], n[["sasbdb_id", "angular_unit", "path"]]]).set_index("sasbdb_id")


def load_exp(path, unit):
    q, i, s = read_dat(path)
    if unit == "1/nm":
        q = q / 10.0
    return q, i, s


def wls(model, i, s):
    """Reduced chi-squared of c*model + b against (i, s) with c, b free (weights 1/s^2)."""
    X = np.column_stack([model, np.ones_like(model)]) / s[:, None]
    (c, b), *_ = np.linalg.lstsq(X, i / s, rcond=None)
    r = (i - (c * model + b)) / s
    return float(np.sum(r ** 2)), float(c), float(b)


def debye(xyz_frames, q):
    out = np.zeros(len(q))
    for x in xyz_frames:
        d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1).ravel()
        for k, qq in enumerate(q):
            out[k] += np.sinc(qq * d / np.pi).sum()
    return out / len(xyz_frames)


def pulchra(ca_pdb):
    r = subprocess.run([PULCHRA, "-v", str(ca_pdb)], capture_output=True, text=True, check=True)
    t = r.stdout + r.stderr
    dev = re.search(r"deviation: average = ([\d.]+), max = ([\d.]+)", t)
    left = re.search(r"WARNING: (\d+) steric conflict", t)
    return Path(str(ca_pdb).replace(".pdb", ".rebuilt.pdb")), dict(
        dev_avg=float(dev.group(1)) if dev else np.nan, dev_max=float(dev.group(2)) if dev else np.nan,
        left=int(left.group(1)) if left else 0, n_daa=t.count("D-aa detected"))


def read_ca(path):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path) if l.startswith("ATOM") and l[12:16].strip() == "CA"])


def process(task):
    ff, tid, sid, unit, path, work, out = task
    d = Path(work) / ff / tid
    frames = sorted(d.glob("f[0-9][0-9].pdb"))
    q_e, i_e, s_e = load_exp(path, unit)
    no_sigma = not np.any(np.isfinite(s_e) & (s_e > 0))        # two-column profile (SASDNV3): only the 2% error model applies
    if no_sigma:
        s_e = 0.02 * np.abs(i_e)
    partials, qc, cas, rg_aa = [], [], [], []
    for f in frames:
        rb, info = pulchra(f)
        n_heavy = sum(1 for l in open(rb) if l.startswith("ATOM") and l[76:78].strip() != "H" and not l[12:16].strip().startswith("H"))
        info["n_heavy"] = n_heavy
        qc.append(info)
        partials.append(ft.partial_profile(rb))
        xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(rb) if l.startswith("ATOM") and not l[12:16].strip().startswith("H")])
        rg_aa.append(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean()))
        cas.append(read_ca(f))
        rb.unlink()
    avg = ft.average_partials(partials)
    keep = (q_e >= q_e.min()) & (q_e <= QMAX_FIT) & np.isfinite(i_e) & (s_e > 0)
    qf, i_f, s_f = q_e[keep], i_e[keep], s_e[keep]
    s2 = 0.02 * np.abs(i_f) if no_sigma else np.sqrt(s_f ** 2 + (0.02 * np.abs(i_f)) ** 2)
    n = len(qf)

    def score(model):
        return wls(model, i_f, s_f)[0] / (n - 2), wls(model, i_f, s2)[0] / (n - 2)

    q0, i0 = ft.curve(avg, 1.0, 0.0)
    m0 = np.interp(qf, q0, i0)
    res = dict(ff=ff, traj_id=tid, sasbdb_id=sid, n_res=len(cas[0]), n_frames=len(frames), n_points=n, q_min=float(qf.min()), q_max=float(qf.max()), no_sigma=no_sigma)
    res["chi2_fx0"], res["chi2_fx0_2pct"] = score(m0)
    best = None
    for c1 in C1S:
        for c2 in C2S:
            q1, i1 = ft.curve(avg, c1, c2)
            chi, c, b = wls(np.interp(qf, q1, i1), i_f, s_f)
            if best is None or chi < best[0]:
                best = (chi, c1, c2, c, b)
    res["chi2_fit"] = best[0] / (n - 4)
    res["c1"], res["c2"] = best[1], best[2]
    q1, i1 = ft.curve(avg, best[1], best[2])
    res["chi2_fit_2pct"] = wls(np.interp(qf, q1, i1), i_f, s2)[0] / (n - 4)      # same (c1, c2), 2% floor
    qd = np.linspace(0.0, QMAX_FIT, 51)[1:]
    dm = np.interp(qf, qd, debye(cas, qd))
    res["chi2_debye"], res["chi2_debye_2pct"] = score(dm)
    if no_sigma:
        for k in ("chi2_fx0", "chi2_fit", "chi2_debye"):
            res[k] = np.nan
    res["rg_ca_A"] = float(np.mean([np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()) for x in cas]))
    res["rg_atoms_A"] = float(np.mean(rg_aa))
    qcdf = pd.DataFrame(qc)
    res.update(dev_avg=qcdf.dev_avg.mean(), dev_max=qcdf.dev_max.max(), frames_with_conflicts=int((qcdf.left > 0).sum()), mean_conflicts_left=qcdf.left.mean(),
               mean_daa_fixed=qcdf.n_daa.mean(), min_heavy=int(qcdf.n_heavy.min()))
    c0, b0 = wls(m0, i_f, s_f)[1:]
    qq = np.interp(qf, q1, i1)
    cb, bb = wls(qq, i_f, s_f)[1:]
    Path(out, "curves").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out) / "curves" / f"{ff}_{tid}.npz", q=qf, i_exp=i_f, s_exp=s_f, i_fit=cb * qq + bb, i_fx0=c0 * m0 + b0,
                        i_debye=wls(dm, i_f, s_f)[1] * dm + wls(dm, i_f, s_f)[2], c1=best[1], c2=best[2])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/private/tmp/claude-501/s/347483577582/scratchpad/m6_work")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--ff", nargs="*", default=["c2", "mr", "gg"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--csv", default="m6_runs.csv")
    a = ap.parse_args()
    bench = pd.read_csv(BENCH)
    man = manifest()
    tasks = []
    done = set()
    csv = Path(a.out) / a.csv
    if csv.exists():
        old = pd.read_csv(csv)
        done = set(zip(old.ff, old.traj_id))
    for r in bench.itertuples():
        if a.only and r.traj_id not in a.only:
            continue
        if r.sasbdb_id not in man.index:
            print("no stored profile for", r.traj_id, r.sasbdb_id, flush=True)
            continue
        for ff in a.ff:
            if (ff, r.traj_id) in done or not (Path(a.work) / ff / r.traj_id).exists():
                continue
            tasks.append((ff, r.traj_id, r.sasbdb_id, man.loc[r.sasbdb_id, "angular_unit"], man.loc[r.sasbdb_id, "path"], a.work, a.out))
    tasks.sort(key=lambda t: -len(list((Path(a.work) / t[0] / t[1]).glob("f00.pdb"))) )
    print(len(tasks), "tasks", flush=True)
    with Pool(a.procs) as pool:
        for k, res in enumerate(pool.imap_unordered(process, tasks), 1):
            pd.DataFrame([res]).round(5).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            print(f"[{k}/{len(tasks)}] {res['ff']} {res['traj_id']} N={res['n_res']} chi2 (2% floor) debye {res['chi2_debye_2pct']:.2f} fx0 {res['chi2_fx0_2pct']:.2f} fit {res['chi2_fit_2pct']:.2f} (c1 {res['c1']:.2f} c2 {res['c2']:.2f})", flush=True)


if __name__ == "__main__":
    main()
