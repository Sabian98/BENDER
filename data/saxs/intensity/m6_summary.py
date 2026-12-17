"""M6 step 3: summarize the SAXS intensity comparison (reads m6_runs.csv from backmap_fit.py).

  /Users/taseef/miniforge3/envs/saxs/bin/python -I m6_summary.py [--boot 2000] [--seed 20261216]

Reduced chi-squared of the ensemble-average profile against the measured SASBDB profile (free scale and flat background, data minimum to 0.25 1/A)
for three curves per force field (bead-level Debye, FoXS with c1 = 1 and c2 = 0, FoXS with c1 and c2 fitted), with the reported errors and with a
2% error floor added in quadrature. 95% intervals resample proteins (as the rest of the benchmark). Writes m6_summary.csv and m6_summary.txt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m5_uncertainty"))
import ci_numbers as c1  # noqa: E402

CODE = Path("/Users/taseef/Downloads/Scripts/Nu Project/BENDER-code")
FF = {"c2": "CALVADOS-2", "mr": "MPIPI-Recharged", "gg": "MPIPI-GG"}
CURVES = {"debye": "bead-level Debye", "fx0": "FoXS, c1 = 1, c2 = 0", "fit": "FoXS, c1 and c2 fitted"}


def sh(cond, *xs):
    """Share (percent) of constructs where cond holds, over those with every chi-squared defined."""
    bad = np.any([np.isnan(x) for x in xs], axis=0)
    c = np.where(bad, np.nan, cond.astype(float))
    return float(np.nanmean(c) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261216)
    a = ap.parse_args()
    runs = pd.read_csv(HERE / "m6_runs.csv")
    have = runs.groupby("traj_id").ff.nunique()
    ids = have[have == 3].index.tolist()
    runs = runs[runs.traj_id.isin(ids)]
    bench = pd.read_csv(CODE / "data/saxs/recharged_vs_saxs.csv")
    bench["group"] = bench.uniprot_id.where(bench.uniprot_id.notna(), bench.protein_name).astype(str)
    b = bench.set_index("traj_id").loc[ids].reset_index()
    W = {ff: runs[runs.ff == ff].set_index("traj_id").loc[ids] for ff in FF}
    n = len(ids)
    boot = c1.Boot(b.group.to_numpy(), a.seed)
    X = {(ff, cv, fl): W[ff][f"chi2_{cv}{fl}"].to_numpy(float) for ff in FF for cv in CURVES for fl in ("", "_2pct")}
    S = {}
    for ff in FF:
        for cv in CURVES:
            for fl in ("", "_2pct"):
                x = X[(ff, cv, fl)]
                S[f"{ff}_{cv}{fl}_median"] = (lambda i, x=x: float(np.nanmedian(x[i])))
                S[f"{ff}_{cv}{fl}_below2"] = (lambda i, x=x: sh(x[i] < 2, x[i]))
                S[f"{ff}_{cv}{fl}_below5"] = (lambda i, x=x: sh(x[i] < 5, x[i]))
        S[f"{ff}_fit_over_debye_median"] = (lambda i, ff=ff: float(np.nanmedian(X[(ff, 'fit', '_2pct')][i] / X[(ff, 'debye', '_2pct')][i])))
        S[f"{ff}_fit_over_fx0_median"] = (lambda i, ff=ff: float(np.nanmedian(X[(ff, 'fit', '_2pct')][i] / X[(ff, 'fx0', '_2pct')][i])))
    for cv in CURVES:
        for fl in ("", "_2pct"):
            for k in ("mr", "gg"):
                S[f"{k}_vs_c2_{cv}{fl}_ratio_median"] = (lambda i, k=k, cv=cv, fl=fl: float(np.nanmedian(X[(k, cv, fl)][i] / X[("c2", cv, fl)][i])))
                S[f"{k}_lower_than_c2_{cv}{fl}"] = (lambda i, k=k, cv=cv, fl=fl: sh(X[(k, cv, fl)][i] < X[("c2", cv, fl)][i], X[(k, cv, fl)][i], X[("c2", cv, fl)][i]))
            S[f"c2_lowest_{cv}{fl}"] = (lambda i, cv=cv, fl=fl: sh((X[("c2", cv, fl)][i] <= X[("mr", cv, fl)][i]) & (X[("c2", cv, fl)][i] <= X[("gg", cv, fl)][i]), X[("c2", cv, fl)][i], X[("mr", cv, fl)][i], X[("gg", cv, fl)][i]))
            S[f"mr_lowest_{cv}{fl}"] = (lambda i, cv=cv, fl=fl: sh((X[("mr", cv, fl)][i] < X[("c2", cv, fl)][i]) & (X[("mr", cv, fl)][i] <= X[("gg", cv, fl)][i]), X[("c2", cv, fl)][i], X[("mr", cv, fl)][i], X[("gg", cv, fl)][i]))
            S[f"gg_lowest_{cv}{fl}"] = (lambda i, cv=cv, fl=fl: sh((X[("gg", cv, fl)][i] < X[("c2", cv, fl)][i]) & (X[("gg", cv, fl)][i] < X[("mr", cv, fl)][i]), X[("c2", cv, fl)][i], X[("mr", cv, fl)][i], X[("gg", cv, fl)][i]))
    res = c1.run(S, boot, a.boot)
    pd.DataFrame([dict(statistic=k, estimate=v[0], lo=v[1], hi=v[2], n=n) for k, v in res.items()]).round(6).to_csv(HERE / "m6_summary.csv", index=False)

    L = []
    P = L.append
    f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"  # noqa: E731
    g = lambda t: f"{t[0]:.0f}% [{t[1]:.0f}, {t[2]:.0f}]"  # noqa: E731
    P(f"constructs with a measured profile and runs in all three force fields: {n}; runs per force field: " + ", ".join(f"{FF[k]} {len(W[k])}" for k in FF))
    for fl, lab in (("", "reported errors"), ("_2pct", "2% error floor")):
        P(f"\nMedian reduced chi-squared, {lab} (95% interval over proteins), share below 2 and below 5")
        for cv, cl in CURVES.items():
            for ff in FF:
                P(f"  {cl:24s} {FF[ff]:16s} {f(res[f'{ff}_{cv}{fl}_median'])}  below 2: {g(res[f'{ff}_{cv}{fl}_below2'])}  below 5: {g(res[f'{ff}_{cv}{fl}_below5'])}")
        P(f"Force-field comparison ({lab}); ratio of chi-squared to CALVADOS-2 (median) and share of constructs with lower chi-squared than CALVADOS-2")
        for cv, cl in CURVES.items():
            P(f"  {cl:24s} MPIPI-Recharged ratio {f(res[f'mr_vs_c2_{cv}{fl}_ratio_median'])} lower {g(res[f'mr_lower_than_c2_{cv}{fl}'])} | MPIPI-GG ratio {f(res[f'gg_vs_c2_{cv}{fl}_ratio_median'])} lower {g(res[f'gg_lower_than_c2_{cv}{fl}'])}")
            P(f"  {cl:24s} lowest chi-squared of the three: CALVADOS-2 {g(res[f'c2_lowest_{cv}{fl}'])}, MPIPI-Recharged {g(res[f'mr_lowest_{cv}{fl}'])}, MPIPI-GG {g(res[f'gg_lowest_{cv}{fl}'])}")
    P("\nEffect of the solvent terms (chi-squared with fitted c1, c2 over chi-squared of the bead-level curve and over FoXS with c1 = 1, c2 = 0; 2% floor; median)")
    for ff in FF:
        P(f"  {FF[ff]:16s} over Debye {f(res[f'{ff}_fit_over_debye_median'])}; over c1 = 1, c2 = 0 {f(res[f'{ff}_fit_over_fx0_median'])}")
    P("\nFitted solvent parameters (median; share at the FoXS limits c1 = 0.95 or 1.05, c2 = -0.5 or 2.0)")
    for ff in FF:
        w = W[ff]
        P(f"  {FF[ff]:16s} c1 {w.c1.median():.2f}, c2 {w.c2.median():.2f}; c1 at a limit in {np.mean((w.c1 <= 0.95 + 1e-6) | (w.c1 >= 1.05 - 1e-6)) * 100:.0f}%, c2 at a limit in {np.mean((w.c2 <= -0.5 + 1e-6) | (w.c2 >= 2.0 - 1e-6)) * 100:.0f}%")
    P("\nBack-mapping quality (per run averages over 50 frames)")
    for ff in FF:
        w = W[ff]
        P(f"  {FF[ff]:16s} backbone deviation {w.dev_avg.mean():.2f} A (largest {w.dev_max.max():.2f} A); frames with a remaining steric conflict {w.frames_with_conflicts.sum() / (50 * len(w)) * 100:.0f}%; "
          f"mirror-image residues fixed per frame {w.mean_daa_fixed.mean():.1f}; Rg of all atoms minus Rg of C-alpha beads {np.median(w.rg_atoms_A - w.rg_ca_A):.2f} A (median)")
    (HERE / "m6_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
