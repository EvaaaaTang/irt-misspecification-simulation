"""Does adding the n-to-p relationship explain more than test length alone?

Fits two versions of the analyze_main.py regression per outcome and estimator, everything else unchanged:
  p only   : y ~ log_p + inv_p + (other factors)
  p + n/p  : y ~ log_ratio + log_p + inv_p + (other factors)   (the main model)
and reports R², BIC, the gain in R² and partial eta² from log2(n/p), its HC3 p-value, the 8x n/p effect, and the
20 -> 1,000 item test-length effect under each version. Repeated without the n = 10 designs.

Usage: .venv/bin/python analyze_p_vs_np.py
Writes outputs/mar_bstd_1rep/analysis/main_p_vs_p_np.csv.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import analyze_main as M

FORMS = {'p only': "log_p + inv_p", 'p + n/p': "log_ratio + log_p + inv_p"}


def compare(g, y):
    g = g.dropna(subset=[y]); rows, fits = [], {}
    for name, form in FORMS.items():
        m = smf.ols(f"{y} ~ {form} + {M.OTHER}", g).fit(); r = m.get_robustcov_results('HC3'); names = list(m.params.index)
        step = {k: v for k, v in M.P_STEP(20, 1000).items() if k in names}
        tl = M.contrast(r, names, step); fits[name] = (m, r)
        rows.append(dict(model=name, r2=m.rsquared, bic=m.bic, test_length=tl['effect'], tl_lo=tl['lo'], tl_hi=tl['hi'],
                         np_8x=3 * m.params.get('log_ratio', np.nan)))
    (a, _), (b, rb) = fits['p only'], fits['p + n/p']; ss = a.ssr - b.ssr
    rows[-1].update(np_eta2=ss / (ss + b.ssr), d_r2=b.rsquared - a.rsquared, d_bic=b.bic - a.bic,
                    np_p=rb.pvalues[list(b.params.index).index('log_ratio')])
    return rows


def main():
    d = M.load(); rows = []
    for est in ('aims', 'tbaem'):
        for subset, g in [('all', d[d.estimator == est]), ('n >= 20', d[(d.estimator == est) & (d.n > 10)])]:
            for y in M.OUTCOMES:
                rows += [dict(estimator=est, outcome=y, subset=subset, **x) for x in compare(g, y)]
    t = pd.DataFrame(rows); t.to_csv(M.OUT / 'main_p_vs_p_np.csv', index=False)
    pd.set_option('display.width', 250); print(t.round(4).to_string())


if __name__ == '__main__':
    main()
