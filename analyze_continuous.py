"""Main-effects regressions with the numeric factors entered as continuous predictors.

n and p enter as log2 (each step in the design doubles or ~2.5x's them), ECV as its value,
contamination as the system fraction, the item fraction and their product (exposed-cell share).
Each continuous model is compared with the categorical one by a nested F-test (lack of fit):
a small F means the straight-line form loses nothing. Slopes are also reported per design SD.

Usage: .venv/bin/python analyze_continuous.py
Writes outputs/mar_bstd_1rep/analysis/continuous_{fit,slopes}.csv.
"""
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import analyze_missingness_study as A

warnings.filterwarnings('ignore')
CAT = "C(capability) + C(item_population) + C(missingness)"
FULL = "C(n) + C(p) + C(ecv) + C(contamination) + " + CAT
CONT = "log2n + log2p + ecv + sys_frac + item_frac + cell_frac + " + CAT


def main():
    out = ROOT / 'outputs/mar_bstd_1rep/analysis'
    d = pd.read_csv(out / 'case_summaries_none_mar.csv')
    d['log2n'], d['log2p'] = np.log2(d.n), np.log2(d.p)
    frac = d.contamination.str.split('x', expand=True).astype(float) / 100
    d['sys_frac'], d['item_frac'] = frac[0], frac[1]; d['cell_frac'] = d.sys_frac * d.item_frac
    fits, slopes = [], []
    for (est, y), g in ((k, d[d.estimator == k[0]].dropna(subset=[k[1]])) for k in
                        [(e, o) for e in ('aims', 'tbaem') for o in A.OUTCOMES]):
        full, cont = smf.ols(f"{y} ~ {FULL}", g).fit(), smf.ols(f"{y} ~ {CONT}", g).fit()
        row = dict(estimator=est, outcome=y, r2_categorical=full.rsquared, r2_continuous=cont.rsquared,
                   df_categorical=int(full.df_model), df_continuous=int(cont.df_model))
        # lack of fit for one factor at a time: categorical for that factor only vs fully categorical
        for name, swap in [('n', ('C(n)', 'log2n')), ('p', ('C(p)', 'log2p')), ('ecv', ('C(ecv)', 'ecv')),
                           ('contamination', ('C(contamination)', 'sys_frac + item_frac + cell_frac'))]:
            m = smf.ols(f"{y} ~ {FULL.replace(swap[0], swap[1])}", g).fit()
            t = anova_lm(m, full); row[f'lof_F_{name}'], row[f'lof_p_{name}'] = t.F[1], t['Pr(>F)'][1]
            row[f'lof_share_{name}'] = (m.ssr - full.ssr) / (g[y].var() * (len(g) - 1) - full.ssr + (m.ssr - full.ssr))
        fits.append(row)
        r = cont.get_robustcov_results('HC3'); ci = r.conf_int(); names = list(cont.params.index)
        for i, term in enumerate(names):
            if term == 'Intercept' or term.startswith('C('): continue
            sd = g[term].std()
            slopes.append(dict(estimator=est, outcome=y, term=term, slope=r.params[i], lo=ci[i][0], hi=ci[i][1],
                               p=r.pvalues[i], per_design_sd=r.params[i] * sd))
    pd.DataFrame(fits).to_csv(out / 'continuous_fit.csv', index=False)
    pd.DataFrame(slopes).to_csv(out / 'continuous_slopes.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(pd.DataFrame(fits).round(4).to_string()); print(pd.DataFrame(slopes).round(4).to_string())


if __name__ == '__main__':
    main()
