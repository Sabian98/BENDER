"""Checks added in revision (Section S11, Tables S13 to S16).

1. Accounting (Table S13): sequences per taxon after the withdrawn-rice exclusion, how many miss the R^2 >= 0.99 fit in
   each force field, and how far the misses fall below it.
2. Robustness (Table S14): the main results recomputed with the primary set (R^2 >= 0.99 in both force fields), with a
   looser cutoff (R^2 >= 0.98), and with an effective exponent from the radius of gyration,
   nu_eff = ln(Rg / R0) / ln N with R0 = 0.1963 nm, which needs no fit and so covers every sequence.
3. Convergence and chain length (Table S15): agreement of nu between the two halves of each production trajectory in
   both force fields, and the Spearman correlation of nu with ln N in each taxon.
4. Charge patterning among charge-rich, nearly neutral IDPs (FCR > 0.35, |NCPR| <= 0.05): the distribution of SCD and
   its correlation with nu (printed for the text).

Usage: python revision_checks.py <bio.csv> <outdir>   (writes tab_accounting.tex, tab_robust.tex, tab_converge.tex,
                                                         tab_sizemeasures.tex)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import DATA  # noqa: E402

TAXA = ['Bacteria', 'Fungi', 'Mammals', 'Plants', 'Protists', 'Viruses']
DESC = ['FCR', 'NCPR', 'SCD', 'SHD', 'f_aro', 'f_P', 'f_G', 'hydropathy_avg', 'f_K', 'f_R', 'logN']
R0 = 0.1963


def f(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '--'
    s = f'{x:.{nd}f}'
    return s.replace('-', '$-$') if s.startswith('-') else s


def table(path, caption, label, header, rows, colspec, note=None):
    body = '\n'.join(' & '.join(str(c) for c in r) + r' \\' for r in rows)
    s = (r'\begin{table}[htbp]' + '\n' + r'\centering' + '\n' + r'\caption{' + caption + '}\n' + r'\label{' + label + '}\n'
         + r'\footnotesize\setlength{\tabcolsep}{4pt}' + '\n' + r'\begin{tabular}{' + colspec + '}\n' + r'\toprule' + '\n'
         + ' & '.join(header) + r' \\' + '\n' + r'\midrule' + '\n' + body + '\n' + r'\bottomrule' + '\n' + r'\end{tabular}' + '\n'
         + (r'\par\smallskip\footnotesize ' + note + '\n' if note else '') + r'\end{table}' + '\n')
    open(path, 'w').write(s)


def main_results(d, ccol, rcol):
    """Branch correlations, FCR-minimum spread and between-taxon variance explained, for exponents in ccol and rcol."""
    out = {'n': len(d)}
    aN = d.NCPR.abs()
    for col, tag in [(ccol, 'C2'), (rcol, 'MR')]:
        out[f'comp_{tag}'] = spearmanr(d.FCR[aN <= 0.05], d[col][aN <= 0.05]).correlation
        out[f'exp_{tag}'] = spearmanr(d.FCR[aN > 0.35], d[col][aN > 0.35]).correlation
        means = d.groupby('kingdom')[col].mean()
        out[f'range_{tag}'] = (means.idxmin(), means.min(), means.idxmax(), means.max())
        p = cross_val_predict(HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0),
                              d[DESC], d[col], cv=KFold(5, shuffle=True, random_state=0))
        g = d.assign(p=p).groupby('kingdom').agg(a=(col, 'mean'), b=('p', 'mean'))
        out[f'var_{tag}'] = 1 - np.sum((g.a - g.b) ** 2) / np.sum((g.a - g.a.mean()) ** 2)
    return out


def main(bio, out):
    os.makedirs(out, exist_ok=True)
    d = pd.read_csv(bio, low_memory=False)
    d['logN'] = np.log(d.length)
    sc = 10 if d.rg_orig.median() > 10 else 1
    d['nueff_c2'] = np.log(d.rg_orig / sc / R0) / d.logN
    d['nueff_mr'] = np.log(d.rg / sc / R0) / d.logN
    okc, okr = d.nu_fit_r2 >= 0.99, d.nu_r2 >= 0.99
    prim = d[okc & okr].dropna(subset=DESC + ['nu_orig', 'nu'])

    # 1. accounting
    rows = []
    for k in TAXA + ['Total']:
        t = d if k == 'Total' else d[d.kingdom == k]
        c, r = t.nu_fit_r2 >= 0.99, t.nu_r2 >= 0.99
        miss = t[~(c & r)]
        rows.append([k, f'{len(t):,}', f'{int((~c).sum()):,}', f'{int((~r).sum()):,}', f'{int((~c & ~r).sum()):,}',
                     f'{int((c & r).sum()):,}', f(miss.nu_fit_r2.median(), 3), f(miss.nu_r2.median(), 3)])
    table(f'{out}/tab_accounting.tex',
          'Sequences per taxon after the removal of 1,422 withdrawn rice entries, the number whose Flory fit misses '
          '$R^2 \\geq 0.99$ in \\textsc{calvados-2} (C2), in Mpipi-Recharged (MR) or in both, the number analyzed, and '
          'the median $R^2$ of the sequences that miss the cutoff.',
          'tab:accounting', ['Taxon', 'Sequences', 'Miss C2', 'Miss MR', 'Miss both', 'Analyzed', 'Median $R^2$ C2',
                             'Median $R^2$ MR'], rows, 'lrrrrrcc')
    miss = d[~(okc & okr)]
    print(f'accounting: {len(d):,} sequences, {len(prim):,} analyzed, {len(miss):,} miss; median R2 of misses C2 '
          f'{miss.nu_fit_r2.median():.3f} MR {miss.nu_r2.median():.3f}; share of misses with both R2 >= 0.98 '
          f'{((miss.nu_fit_r2 >= 0.98) & (miss.nu_r2 >= 0.98)).mean():.2f}; median length analyzed {prim.length.median():.0f} '
          f'missed {miss.length.median():.0f}')

    # 2. robustness
    loose = d[(d.nu_fit_r2 >= 0.98) & (d.nu_r2 >= 0.98)].dropna(subset=DESC + ['nu_orig', 'nu'])
    allseq = d.dropna(subset=DESC + ['nueff_c2', 'nueff_mr'])
    variants = [('$\\nu$, $R^2 \\geq 0.99$ (primary)', main_results(prim, 'nu_orig', 'nu')),
                ('$\\nu$, $R^2 \\geq 0.98$', main_results(loose, 'nu_orig', 'nu')),
                ('$\\nu_\\mathrm{eff}$ from $R_g$, all sequences', main_results(allseq, 'nueff_c2', 'nueff_mr'))]
    rows = []
    for lab, r in variants:
        rows.append([lab, f'{r["n"]:,}', f'{f(r["comp_C2"])} / {f(r["comp_MR"])}', f'{f(r["exp_C2"])} / {f(r["exp_MR"])}',
                     f'{r["range_C2"][0]} {f(r["range_C2"][1], 3)} to {r["range_C2"][2]} {f(r["range_C2"][3], 3)}',
                     f'{f(r["var_C2"], 3)} / {f(r["var_MR"], 3)}'])
        print('robustness', lab, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    table(f'{out}/tab_robust.tex',
          'The main results with the primary set, with a looser fit cutoff, and with the effective exponent '
          '$\\nu_\\mathrm{eff} = \\ln(R_g/R_0)/\\ln N$ ($R_0 = 0.1963$ nm), which needs no scaling fit and so covers every '
          'sequence. Correlations are Spearman $\\rho$ between FCR and the exponent among IDPs with $|$NCPR$|$ of 0.05 or '
          'less (compacting) and above 0.35 (expanding), and the variance explained is the share of the variance among '
          'taxon averages that the nonlinear model without a taxon label reproduces. Pairs give \\textsc{calvados-2} / '
          'Mpipi-Recharged, and the range of taxon averages is given for \\textsc{calvados-2}.',
          'tab:robust', ['Exponent and set', 'IDPs', 'Compacting $\\rho$', 'Expanding $\\rho$', 'Taxon averages (C2)',
                         'Variance explained'], rows, 'lrcccc')

    # 3. convergence and length
    B = pd.read_csv(DATA / 'bender_bio' / 'BENDER_BIO.csv', low_memory=False).set_index('UniProt_ID')
    N = pd.read_csv(DATA / 'mpipi_recharged' / 'recharged_300K_nu.csv').set_index('UniProt_ID')
    ids = prim.UniProt_ID
    hc, hr = B.loc[ids, ['nu_half1', 'nu_half2']].dropna(), N.loc[ids, ['nu_half1', 'nu_half2']].dropna()
    conv = {}
    for tag, h in [('C2', hc), ('MR', hr)]:
        dd = (h.nu_half1 - h.nu_half2).abs()
        conv[tag] = (pearsonr(h.nu_half1, h.nu_half2)[0], dd.median(), (dd < 0.02).mean())
    sd = {'C2': prim.nu_orig.std(), 'MR': prim.nu.std()}
    print('convergence', {k: (round(v[0], 3), round(v[1], 4), round(v[2], 3)) for k, v in conv.items()},
          'sd across IDPs', {k: round(v, 4) for k, v in sd.items()},
          'median block SE C2', round(B.loc[ids, 'nu_block_se'].median(), 4), 'MR', round(N.loc[ids, 'nu_block_se'].median(), 4))
    rows = []
    for k in TAXA + ['All']:
        t = prim if k == 'All' else prim[prim.kingdom == k]
        rows.append([k, f'{int(t.length.median())}', f(spearmanr(t.logN, t.nu_orig).correlation),
                     f(spearmanr(t.logN, t.nu).correlation)])
    table(f'{out}/tab_converge.tex',
          'Chain length and convergence. Median chain length $N$ of the analyzed IDPs of each taxon and the Spearman $\\rho$ between $\\ln N$ and $\\nu$ '
          'in \\textsc{calvados-2} (C2) and Mpipi-Recharged (MR).',
          'tab:converge', ['Taxon', 'Median $N$', '$\\rho(\\ln N, \\nu)$ C2', '$\\rho(\\ln N, \\nu)$ MR'], rows, 'lccc',
          note=(f'Split-half agreement of $\\nu$ over all analyzed IDPs, Pearson $r$ between the two halves of the production '
                f'trajectory, median absolute difference, and share of IDPs that differ by less than 0.02: '
                f'\\textsc{{calvados-2}} {f(conv["C2"][0])}, {f(conv["C2"][1], 3)}, {100 * conv["C2"][2]:.0f}\\%; '
                f'Mpipi-Recharged {f(conv["MR"][0])}, {f(conv["MR"][1], 3)}, {100 * conv["MR"][2]:.0f}\\%. The standard '
                f'deviation of $\\nu$ across IDPs is {f(sd["C2"], 3)} and {f(sd["MR"], 3)}.').replace(': ', ', ', 1))
    for col, tag in [('nu_orig', 'C2'), ('nu', 'MR')]:
        aN = prim.NCPR.abs()
        for lo, hi, br in [(0, 0.05, 'compacting'), (0.35, 1, 'expanding')]:
            s = prim[(aN <= hi) & (aN > lo)] if lo else prim[aN <= hi]
            res = np.polyfit(s.logN, s.FCR, 1); rf = s.FCR - np.polyval(res, s.logN)
            res2 = np.polyfit(s.logN, s[col], 1); rn = s[col] - np.polyval(res2, s.logN)
            print(f'length-controlled {br} {tag}: partial rho(FCR, nu | ln N) = {spearmanr(rf, rn).correlation:+.2f}')

    # 3b. size measures: the two branches with the exponent and with length-corrected Rg and end-to-end distance
    Bree = B.loc[ids, 'ree'].values
    pm = prim.assign(ree_c2=Bree)
    aN = pm.NCPR.abs(); m1, m2 = aN <= 0.05, aN > 0.35
    def resid(col):
        b, a = np.polyfit(pm.logN, np.log(pm[col]), 1)
        return np.log(pm[col]) - (a + b * pm.logN)
    rows = []
    for lab, c2, mr in [('Scaling exponent $\\nu$', pm.nu_orig, pm.nu),
                        ('$R_g$ relative to the length trend', resid('rg_orig'), resid('rg')),
                        ('$R_{ee}$ relative to the length trend', resid('ree_c2'), resid('ree'))]:
        rows.append([lab] + [f'{f(spearmanr(pm.FCR[m], v[m]).correlation)}' for v in (c2, mr) for m in (m1, m2)])
    # bio.csv carries the Mpipi-Recharged A0, so each force field's prefactor is read from its own source table
    a0 = {'C2': B.loc[ids, 'A0'].values, 'MR': N.loc[ids, 'A0'].values}
    rows.append(['Prefactor $A_0$'] + [f(spearmanr(pm.FCR[m], a0[t][m.values]).correlation) for t in ('C2', 'MR') for m in (m1, m2)])
    table(f'{out}/tab_sizemeasures.tex',
          'Spearman $\\rho$ between FCR and three measures of chain size among IDPs with $|$NCPR$|$ of 0.05 or less '
          '(compacting) and above 0.35 (expanding), in \\textsc{calvados-2} (C2) and Mpipi-Recharged (MR). $R_g$ and '
          '$R_{ee}$ are taken relative to a fit of their logarithm against $\\ln N$. The last row gives the prefactor '
          '$A_0$ of the scaling fit.',
          'tab:sizemeasures', ['Size measure', 'C2 compacting', 'C2 expanding', 'MR compacting', 'MR expanding'],
          rows, 'lcccc')
    print('size measures', rows)

    # 4. patterning among charge-rich, nearly neutral IDPs
    cp = prim[(prim.FCR > 0.35) & (prim.NCPR.abs() <= 0.05)]
    print(f'patterning: {len(cp)} charge-rich nearly neutral IDPs, SCD median {cp.SCD.median():.2f} '
          f'(IQR {cp.SCD.quantile(.25):.2f} to {cp.SCD.quantile(.75):.2f}), share below -5 {(cp.SCD < -5).mean():.3f}; '
          f'rho(SCD, nu) C2 {spearmanr(cp.SCD, cp.nu_orig).correlation:+.2f} MR {spearmanr(cp.SCD, cp.nu).correlation:+.2f}; '
          f'kappa median {cp.kappa.median():.3f}, rho(kappa, nu) C2 {spearmanr(cp.kappa, cp.nu_orig).correlation:+.2f} '
          f'MR {spearmanr(cp.kappa, cp.nu).correlation:+.2f}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
