"""No-missingness regressions, per estimator, with the short-benchmark levels added.

Combines the main single-replication factorial (p = 100..1000) with outputs/short_p_1rep
(p = 20, 50), refits the main-effects OLS with p = 100 kept as the reference, and summarizes
the clean 20-replication n×p grid at all six p levels.

Usage: .venv/bin/python analyze_short_p.py [--with-mar]
Writes outputs/short_p_1rep/analysis/*.csv (regressions fit separately for AIMS and TBAEM).
With --with-mar, adds a none/MAR missingness factor and writes outputs/short_p_1rep/analysis_mar/*.csv.
With --mar-bstd, takes MAR fits (all p) from outputs/mar_bstd_1rep, where item difficulty in the
missingness propensity is standardized by the bank's own spread, and writes outputs/mar_bstd_1rep/analysis/*.csv.
"""
import re, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import analyze_missingness_study as A
import simulation_design as sim

warnings.filterwarnings('ignore')
FACTORS = ['n', 'p', 'capability', 'item_population', 'ecv', 'contamination']


def factorial(mechanisms=('none',)):
    old = pd.read_csv(ROOT / 'outputs/missingness_1rep/analysis/case_summaries.csv')
    old = old[old.missingness.isin(mechanisms)]
    new, failures = A.load(ROOT / 'outputs/short_p_1rep')
    new = new[new.missingness.isin(mechanisms)].reset_index(drop=True)
    systems = A.per_system_errors(new)
    new['top_bias'] = systems[systems.quartile == 3].groupby('case').error.mean().reindex(new.index)
    frame = pd.concat([old, new.drop(columns='path')], ignore_index=True)
    return frame, len(failures)


def factorial_bstd():
    none, _ = factorial(('none',))
    mar, failures = A.load(ROOT / 'outputs/mar_bstd_1rep')
    systems = A.per_system_errors(mar)
    mar['top_bias'] = systems[systems.quartile == 3].groupby('case').error.mean().reindex(mar.index)
    return pd.concat([none, mar.drop(columns='path')], ignore_index=True), len(failures)


def regressions(frame, out, factors=FACTORS):
    tests, coefs = [], []
    for estimator, data in frame.groupby('estimator'):
        t, c = regress(data, factors)
        tests += [dict(estimator=estimator, **x) for x in t]; coefs += [dict(estimator=estimator, **x) for x in c]
    pd.DataFrame(tests).to_csv(out / 'factor_tests.csv', index=False)
    pd.DataFrame(coefs).to_csv(out / 'coefficients_ci.csv', index=False)


def regress(frame, factors=FACTORS):
    form = lambda y: y + ' ~ ' + ' + '.join(f"C({x}, Treatment({A.REFERENCE[x]!r}))" for x in factors)
    tests, coefs = [], []
    for y in A.OUTCOMES:
        d = frame.dropna(subset=[y]); m = smf.ols(form(y), d).fit(); r = m.get_robustcov_results('HC3')
        names = list(m.params.index); ci = r.conf_int()
        for i, name in enumerate(names):
            coefs.append(dict(outcome=y, term=A.clean_coefficient(name), coef=r.params[i], lo=ci[i][0], hi=ci[i][1], p=r.pvalues[i]))
        table = anova_lm(m, typ=2); resid = table.loc['Residual', 'sum_sq']
        for term in table.index[:-1]:
            idx = [i for i, name in enumerate(names) if name.startswith(term)]
            R = np.zeros((len(idx), len(names)))
            for k, i in enumerate(idx): R[k, i] = 1
            w = r.f_test(R)
            tests.append(dict(outcome=y, factor=A.clean_term(term), df=len(idx), F_hc3=float(np.squeeze(w.fvalue)),
                              p_hc3=float(w.pvalue), eta2=table.loc[term, 'sum_sq'] / (table.loc[term, 'sum_sq'] + resid),
                              r2=m.rsquared, nobs=len(d)))
    return tests, coefs


def grid(out):
    rows = []
    for path in sorted((ROOT / 'outputs/np_grid_20rep').glob('*/rep*/selected_parameters.npz')):
        rep, n, p = map(int, re.match(r'rep(\d+)_n(\d+)_p(\d+)', path.parent.name).groups())
        truth = sim.generate(sim.Condition(n, p, 'stewart_kde', 'kde', 1.), rep)['theta']
        est = np.load(path)['theta_hat']; e = est - truth
        rows.append(dict(estimator=path.parent.parent.name, rep=rep, n=n, p=p, rmse=np.sqrt(np.mean(e ** 2)), bias=e.mean(),
                         rmse_first10=np.sqrt(np.mean(e[:10] ** 2)),
                         spearman=pd.Series(est).corr(pd.Series(truth), method='spearman')))
    table = pd.DataFrame(rows); table.to_csv(out / 'grid_all_p.csv', index=False)
    return table


def main():
    if '--mar-bstd' in sys.argv:
        out = ROOT / 'outputs/mar_bstd_1rep/analysis'; out.mkdir(parents=True, exist_ok=True)
        frame, failures = factorial_bstd()
        frame.to_csv(out / 'case_summaries_none_mar.csv', index=False)
        print('fits', frame.groupby(['estimator', 'missingness', 'p']).size().unstack().to_string(), 'failures', failures)
        regressions(frame, out, FACTORS + ['missingness'])
        frame.groupby(['estimator', 'missingness', 'p']).theta_rmse.mean().unstack().to_csv(out / 'rmse_by_missingness_p.csv')
        return
    if '--with-mar' in sys.argv:
        out = ROOT / 'outputs/short_p_1rep/analysis_mar'; out.mkdir(parents=True, exist_ok=True)
        frame, failures = factorial(('none', 'mar'))
        frame.to_csv(out / 'case_summaries_none_mar.csv', index=False)
        print('fits', frame.groupby(['estimator', 'missingness', 'p']).size().unstack().to_string(), 'failures', failures)
        regressions(frame, out, FACTORS + ['missingness'])
        frame.groupby(['estimator', 'missingness', 'p']).theta_rmse.mean().unstack().to_csv(out / 'rmse_by_missingness_p.csv')
        return
    out = ROOT / 'outputs/short_p_1rep/analysis'; out.mkdir(parents=True, exist_ok=True)
    frame, failures = factorial()
    frame.to_csv(out / 'case_summaries_all_p.csv', index=False)
    print('fits', frame.groupby(['estimator', 'p']).size().unstack().to_string(), 'failures', failures)
    regressions(frame, out)
    frame.groupby(['estimator', 'p', 'n']).theta_rmse.mean().unstack().to_csv(out / 'rmse_by_n_p.csv')
    g = grid(out)
    print(g.groupby(['estimator', 'p', 'n']).size().unstack())


if __name__ == '__main__':
    main()
