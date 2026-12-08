"""Reduced chi-squared between simulated and measured SAXS profiles for the 63 constructs.

Usage: python saxs_chi2.py <saxs_eval_63.csv> <iq_cache_dir> <sasbdb_profiles_dir> <outdir>
       (writes <outdir>/saxs63_chi2.csv)

Simulated I(q)/I(0) curves come from the bead-level Debye caches
(<iq_cache_dir>/{calvados,recharged,mpipi}_iq_cache.json, keyed by traj_id, q in 1/nm).
Measured profiles are the SASBDB .dat files (q, I, sigma), with angular units read from
manifest.tsv and converted to 1/nm. On the measured q grid within the cache range, the
simulated curve is interpolated and mapped onto the data as c*I_sim + b, with the scale c and
a flat background b found by weighted linear least squares (weights 1/sigma^2). The reduced
chi-squared uses N - 2 degrees of freedom.
"""
import json
import sys

import numpy as np
import pandas as pd

FF = {'calvados': 'chi2_cal', 'recharged': 'chi2_rech', 'mpipi': 'chi2_gg'}


def read_dat(path):
    """Numeric rows with at least three columns (q, I, sigma); header lines are skipped."""
    rows = []
    for line in open(path, errors='ignore'):
        p = line.split()
        if len(p) < 3:
            continue
        try:
            rows.append([float(x) for x in p[:3]])
        except ValueError:
            continue
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2]


def chi2_fit(q_sim, i_sim, q, i, s):
    """Reduced chi-squared of c*I_sim + b against (i, s), with c and b by weighted least squares."""
    keep = (q >= q_sim[0]) & (q <= q_sim[-1]) & np.isfinite(i) & (s > 0)
    q, i, s = q[keep], i[keep], s[keep]
    model = np.interp(q, q_sim, i_sim)
    X = np.column_stack([model, np.ones_like(model)]) / s[:, None]
    (c, b), *_ = np.linalg.lstsq(X, i / s, rcond=None)
    resid = (i - (c * model + b)) / s
    return float(np.sum(resid ** 2) / (len(q) - 2)), len(q), float(q.min()), float(q.max()), float(c), float(b)


def main(eval_csv, cache_dir, prof_dir, outdir):
    ev = pd.read_csv(eval_csv)[['traj_id', 'sasbdb_id']]
    man = pd.read_csv(f'{prof_dir}/manifest.tsv', sep='\t').set_index('sasbdb_id')
    caches = {k: json.load(open(f'{cache_dir}/{k}_iq_cache.json')) for k in FF}
    rows = []
    for r in ev.itertuples():
        q, i, s = read_dat(f'{prof_dir}/{r.sasbdb_id}.dat')
        if man.loc[r.sasbdb_id, 'angular_unit'] == '1/A':
            q = q * 10.0
        row = {'traj_id': r.traj_id, 'sasbdb_id': r.sasbdb_id}
        for k, col in FF.items():
            qs = np.asarray(caches[k]['q'])
            chi, n, q0, q1, c, b = chi2_fit(qs, np.asarray(caches[k][r.traj_id]), q, i, s)
            row[col] = chi
            if k == 'calvados':
                row.update(n_points=n, q_min_nm=q0, q_max_nm=q1)
            row[col.replace('chi2', 'bg_frac')] = b / (c + b) if c + b else np.nan  # background share of I at q -> 0
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(f'{outdir}/saxs63_chi2.csv', index=False)
    for col in FF.values():
        v = out[col]
        print(f'{col}: median {v.median():.2f}, IQR {v.quantile(.25):.2f} to {v.quantile(.75):.2f}, '
              f'below 2 in {np.mean(v < 2):.0%}, below 5 in {np.mean(v < 5):.0%}')
    print('constructs with negative scale or background share above 0.5:',
          int(((out.filter(like='bg_frac') > 0.5) | (out.filter(like='bg_frac') < -0.5)).any(axis=1).sum()))


if __name__ == '__main__':
    main(*sys.argv[1:5])
