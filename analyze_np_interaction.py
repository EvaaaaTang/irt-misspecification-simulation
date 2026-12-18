"""Does n > p behave differently? Ratio/size reparameterization and n×p interaction tests.

ratio = log2(n/p), size = log2(sqrt(n p)); ratio + size is the same fit as log2 n + log2 p, but its
slopes answer "higher ratio at fixed size" and "bigger design at fixed ratio". ratio² adds curvature.
The interaction tests keep n and p as categories and add, in turn: every n×p cell, log2 n · log2 p,
the hinge max(0, ratio) (zero while n <= p), and an n > p indicator.
It also compares ways of entering n and p (separately, n/p as categories, one log-ratio slope, every
cell, p only) and tests whether the log n and log p slopes are equal and opposite (a pure ratio effect).
Other factors enter as in analyze_main.py: ECV and exposed-cell share as slopes, the rest as categories.

Usage: .venv/bin/python analyze_np_interaction.py
Writes outputs/mar_bstd_1rep/analysis/np_{versions,ratio_size,interaction}.csv.
"""
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parent
warnings.filterwarnings('ignore')
REST = "ecv_drop + exposed_pct + C(capability) + C(item_population) + C(missingness)"
VERSIONS = {'separate': "C(n) + C(p)", 'ratio_categories': "C(ratio_cat)", 'ratio_log': "ratio",
            'cells': "C(n) * C(p)", 'p_only': "C(p)"}
OUTCOMES = ['theta_rmse', 'theta_spearman', 'theta_bias', 'top_bias', 'b_common_rmse']


def main():
    out = ROOT / 'outputs/mar_bstd_1rep/analysis'
    d = pd.read_csv(out / 'case_summaries_none_mar.csv')
    d['ratio'], d['size'] = np.log2(d.n / d.p), np.log2(np.sqrt(d.n * d.p))
    d['ln'], d['lp'] = np.log2(d.n), np.log2(d.p)
    d['ratio_cat'] = (d.n / d.p).round(4); d['ecv_drop'] = (1 - d.ecv) / .1
    frac = d.contamination.str.split('x', expand=True).astype(float); d['exposed_pct'] = frac[0] * frac[1] / 100
    d['hinge'], d['n_gt_p'] = np.maximum(0, d.ratio), (d.n > d.p).astype(int)
    rs, inter, versions = [], [], []
    for y in OUTCOMES:
        for est in ('aims', 'tbaem'):
            g = d[d.estimator == est].dropna(subset=[y]); tss = ((g[y] - g[y].mean()) ** 2).sum()
            row = dict(estimator=est, outcome=y)
            for k, v in VERSIONS.items(): row[f'r2_{k}'] = smf.ols(f"{y} ~ {v} + {REST}", g).fit().rsquared
            m = smf.ols(f"{y} ~ ln + lp + {REST}", g).fit(cov_type='HC3'); t = m.t_test('ln + lp = 0')
            row.update(slope_log2n=m.params.ln, slope_log2p=m.params.lp, equal_opposite_p=float(t.pvalue)); versions.append(row)
            fit = lambda f: smf.ols(f"{y} ~ {f} + {REST}", g).fit()
            a, b, c, cells = fit("ratio"), fit("ratio + size"), fit("ratio + size + I(ratio ** 2)"), fit("C(n) * C(p)")
            rb = b.get_robustcov_results('HC3'); rc = c.get_robustcov_results('HC3'); nb, nc = list(b.params.index), list(c.params.index)
            rs.append(dict(estimator=est, outcome=y, r2_ratio=a.rsquared, r2_ratio_size=b.rsquared, r2_ratio_size_sq=c.rsquared,
                           r2_cells=cells.rsquared, ratio_only_slope=a.params['ratio'],
                           ratio=rb.params[nb.index('ratio')], ratio_p=rb.pvalues[nb.index('ratio')],
                           size=rb.params[nb.index('size')], size_p=rb.pvalues[nb.index('size')],
                           ratio_sq=rc.params[nc.index('I(ratio ** 2)')], ratio_sq_p=rc.pvalues[nc.index('I(ratio ** 2)')]))
            base = "C(n) + C(p) + " + REST
            m0, full = smf.ols(f"{y} ~ {base}", g).fit(), smf.ols(f"{y} ~ {base} + C(n):C(p)", g).fit()
            prod = smf.ols(f"{y} ~ {base} + ln:lp", g).fit()
            row = dict(estimator=est, outcome=y, cells_F=anova_lm(m0, full).F[1], cells_p=anova_lm(m0, full)['Pr(>F)'][1],
                       cells_share=(m0.ssr - full.ssr) / tss, product=prod.params['ln:lp'], product_p=prod.pvalues['ln:lp'])
            for term in ('hinge', 'n_gt_p'):
                r = smf.ols(f"{y} ~ {base} + {term}", g).fit().get_robustcov_results('HC3')
                row.update({term: r.params[-1], f'{term}_lo': r.conf_int()[-1][0], f'{term}_hi': r.conf_int()[-1][1], f'{term}_p': r.pvalues[-1]})
            inter.append(row)
    pd.DataFrame(versions).to_csv(out / 'np_versions.csv', index=False)
    pd.DataFrame(rs).to_csv(out / 'np_ratio_size.csv', index=False)
    pd.DataFrame(inter).to_csv(out / 'np_interaction.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(pd.DataFrame(versions).round(4).to_string()); print(pd.DataFrame(rs).round(4).to_string()); print(pd.DataFrame(inter).round(4).to_string())


if __name__ == '__main__':
    main()
