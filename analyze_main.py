"""Main regression: the n-to-p relationship, test length, ECV and contamination as continuous trends.

One OLS per outcome and estimator on the 3,840 fits per estimator in outputs/mar_bstd_1rep
(1,920 conditions x none/MAR):
  y ~ log_ratio + log_p + inv_p + ecv_drop + exposed_pct + C(capability) + C(item_population) + C(missingness)
  log_ratio   = log2(n / p)          -> slope = change per doubling of systems per item, at a fixed test length
  log_p       = log2(p / 100)        \  test-length control: a log trend plus a short-test term that fades as 1/p,
  inv_p       = 100 / p              /  reported as the change from lengthening the test for the same systems
  ecv_drop    = (1 - ECV) / 0.1      -> slope = change per 0.1 drop in ECV
  exposed_pct = systems% x items%    -> slope = change per percentage point of contaminated cells (0, 1, 3, 3, 9)
HC3 robust SEs and joint F-tests, partial eta^2 from dropping each factor's terms. 'range' rows give each factor's
signed effect over its design range, so eta^2 (how much) can be read beside the sign (which way).

Model selection (main_model_selection.csv): candidate n/p and test-length forms are scored on BIC, AIC,
leave-one-(n, p)-cell-out prediction error, lack of fit against a model with every n x p cell, and whether the
fitted test-length curve is monotone over 20-1,000 items. The main form has the lowest BIC summed over capability
RMSE and rank correlation (both estimators) among two-term continuous test-length forms whose curve is monotone. main_np_robustness.csv checks the
ratio slope under the other forms and without the n = 10 designs.
Also checks the linear ECV / contamination forms against categories and refits rank correlation on Fisher z.

Usage: .venv/bin/python analyze_main.py
Writes outputs/mar_bstd_1rep/analysis/main_{factor_tests,coefficients,range_effects,linearity,model_selection,np_robustness}.csv.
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
OUT = ROOT / 'outputs/mar_bstd_1rep/analysis'
# factor -> formula terms
TERMS = {'np_ratio': ["log_ratio"], 'p': ["log_p", "inv_p"], 'ecv': ["ecv_drop"], 'contamination': ["exposed_pct"],
         'capability': ["C(capability, Treatment('normal'))"], 'item_population': ["C(item_population, Treatment('kde'))"],
         'missingness': ["C(missingness, Treatment('none'))"]}
OTHER = ' + '.join(t for k, v in TERMS.items() if k not in ('np_ratio', 'p') for t in v)
FORMULA = ' + '.join(t for v in TERMS.values() for t in v)
OUTCOMES = dict(A.OUTCOMES, theta_spearman_z='Rank correlation, Fisher z')
LP = lambda p: np.log2(p / 100)
# each factor's range contrast: (label, {param: weight})
# lengthening the test for the same systems moves log_p, inv_p and (down) log_ratio
P_STEP = lambda a, b: {'log_p': LP(b) - LP(a), 'inv_p': 100 / b - 100 / a, 'log_ratio': LP(a) - LP(b)}
RANGES = {'np_ratio': ('8× more systems per item (10 → 80 systems, same test length)', {'log_ratio': 3}),
          'p': ('20 → 1,000 items, same systems', P_STEP(20, 1000)),
          'ecv': ('ECV 1.0 → 0.5', {'ecv_drop': 5}),
          'contamination': ('0 → 9% of cells contaminated', {'exposed_pct': 9}),
          'capability': ('normal → real-world', {"C(capability, Treatment('normal'))[T.stewart_kde]": 1}),
          'item_population': ('real-world → Gaussian items', {"C(item_population, Treatment('kde'))[T.gaussian]": 1}),
          'missingness': ('none → MAR', {"C(missingness, Treatment('none'))[T.mar]": 1})}
# extra contrasts that trace the test-length curve
P_LEVELS = [20, 50, 100, 250, 500, 1000]
P_STEPS = [(20, 50), (50, 100), (100, 250), (250, 1000)]
# candidate forms for n and p (the rest of the model is fixed)
MAIN = 'ratio + log p + 1/p (main)'
CANDIDATES = {'ratio only': "log_ratio",
              'ratio + 1/√p': "log_ratio + inv_sqrt_p",
              'ratio + log p': "log_ratio + log_p",
              'ratio + log p + log p²': "log_ratio + log_p + I(log_p ** 2)",
              'ratio + log p + 1/√p': "log_ratio + log_p + inv_sqrt_p",
              MAIN: "log_ratio + log_p + inv_p",
              'ratio + log p + 1/p + 1/√p': "log_ratio + log_p + inv_p + inv_sqrt_p",
              'ratio + p as categories': "log_ratio + C(p)",
              'categorical n + p': "C(n) + C(p)",
              'every n × p cell': "C(n):C(p)"}
PRIMARY = ('theta_rmse', 'theta_spearman')


def load():
    d = pd.read_csv(OUT / 'case_summaries_none_mar.csv')
    d['ecv_drop'] = (1 - d.ecv) / .1
    d['log_ratio'] = np.log2(d.n / d.p); d['log_p'] = LP(d.p); d['inv_p'] = 100 / d.p; d['inv_sqrt_p'] = 10 / np.sqrt(d.p)
    d['cell'] = d.n.astype(str) + 'x' + d.p.astype(str)
    frac = d.contamination.str.split('x', expand=True).astype(float)
    d['exposed_pct'] = frac[0] * frac[1] / 100
    d['theta_spearman_z'] = np.arctanh(d.theta_spearman.clip(upper=.9999))
    return d


def contrast(r, names, weights):
    L = np.zeros(len(names))
    for nm, wt in weights.items(): L[names.index(nm)] = wt
    t = r.t_test(L); ci = np.asarray(t.conf_int()).ravel()
    return dict(effect=float(np.squeeze(t.effect)), lo=ci[0], hi=ci[1], p=float(t.pvalue))


def fit(g, y):
    g = g.dropna(subset=[y]); m = smf.ols(f"{y} ~ {FORMULA}", g).fit(); r = m.get_robustcov_results('HC3')
    names = list(m.params.index); tests, coefs, ranges = [], [], []
    for factor, terms in TERMS.items():
        idx = [i for i, nm in enumerate(names) if any(nm == t or nm.startswith(t + '[') for t in terms)]
        R = np.zeros((len(idx), len(names)))
        for k, i in enumerate(idx): R[k, i] = 1
        w = r.f_test(R)
        rest = ' + '.join(t for f2, v in TERMS.items() if f2 != factor for t in v)
        ss = smf.ols(f"{y} ~ {rest}", g).fit().ssr - m.ssr
        tests.append(dict(factor=factor, df=len(idx), F_hc3=float(np.squeeze(w.fvalue)), p_hc3=float(w.pvalue),
                          eta2=ss / (ss + m.ssr), r2=m.rsquared, nobs=len(g)))
        label, weights = RANGES[factor]
        ranges.append(dict(factor=factor, contrast=label, **contrast(r, names, weights)))
    for a, b in P_STEPS:
        ranges.append(dict(factor='p_step', contrast=f'{a} → {b} items, same systems', **contrast(r, names, P_STEP(a, b))))
    ci = r.conf_int()
    for i, nm in enumerate(names):
        coefs.append(dict(term=A.clean_coefficient(nm) if nm.startswith('C(') else nm, coef=r.params[i], lo=ci[i][0], hi=ci[i][1], p=r.pvalues[i]))
    return tests, coefs, ranges


def linearity(g, y):
    """Variance share lost by the linear ECV / exposed-cell forms against categories."""
    g = g.dropna(subset=[y]); tss = ((g[y] - g[y].mean()) ** 2).sum()
    full = smf.ols(f"{y} ~ {FORMULA.replace('ecv_drop', 'C(ecv)').replace('exposed_pct', 'C(contamination)')}", g).fit()
    row = {}
    for name, other in [('ecv', FORMULA.replace('exposed_pct', 'C(contamination)')),
                        ('contamination', FORMULA.replace('ecv_drop', 'C(ecv)'))]:
        m = smf.ols(f"{y} ~ {other}", g).fit(); t = anova_lm(m, full)
        row[f'{name}_share_lost'] = (m.ssr - full.ssr) / tss; row[f'{name}_p'] = t['Pr(>F)'][1]
    return row


def selection(g, y):
    """Score each candidate n/p form: fit, information criteria, leave-one-cell-out error, lack of fit vs every cell."""
    g = g.dropna(subset=[y]); tss = ((g[y] - g[y].mean()) ** 2).sum()
    cells = smf.ols(f"{y} ~ C(n):C(p) + {OTHER}", g).fit(); rows = []
    for name, form in CANDIDATES.items():
        f = f"{y} ~ {form} + {OTHER}"; m = smf.ols(f, g).fit()
        if name == 'every n × p cell': loco = np.nan  # cannot predict a cell it has not seen
        else:
            err = np.concatenate([(te[y] - smf.ols(f, g[g.cell != c]).fit().predict(te)).values for c, te in g.groupby('cell')])
            loco = np.sqrt(np.mean(err ** 2))
        rows.append(dict(model=name, n_params=int(m.df_model) + 1, r2=m.rsquared, adj_r2=m.rsquared_adj, aic=m.aic, bic=m.bic,
                         loco_rmse=loco, lack_of_fit=(m.ssr - cells.ssr) / tss, monotone=monotone(m, g, form),
                         ratio_slope=m.params.get('log_ratio', np.nan)))
    t = pd.DataFrame(rows)
    for c in ('aic', 'bic'): t[f'd_{c}'] = t[c] - t[c].min()
    return t


def monotone(m, g, form):
    """Is the fitted test-length curve (same systems, everything else fixed) monotone over the design's p levels?"""
    if 'C(n)' in form: return np.nan
    q = g.iloc[[0] * len(P_LEVELS)].copy(); q['p'] = P_LEVELS
    q['log_ratio'] = np.log2(q.n / q.p); q['log_p'] = LP(q.p); q['inv_p'] = 100 / q.p; q['inv_sqrt_p'] = 10 / np.sqrt(q.p)
    step = np.diff(m.predict(q).values)
    return bool((step <= 0).all() or (step >= 0).all())


def robustness(g, y):
    """The log2(n/p) slope under the main form, two other test-length forms, and without n = 10."""
    g = g.dropna(subset=[y]); rows = []
    for name, form, data in [('main', CANDIDATES[MAIN], g), ('log p + log p² for test length', "log_ratio + log_p + I(log_p ** 2)", g),
                             ('log p + 1/p + 1/√p for test length', "log_ratio + log_p + inv_p + inv_sqrt_p", g),
                             ('p as categories', "log_ratio + C(p)", g),
                             ('1/√p alone for test length', "log_ratio + inv_sqrt_p", g), ('main, n ≥ 20 only', CANDIDATES[MAIN], g[g.n > 10])]:
        r = smf.ols(f"{y} ~ {form} + {OTHER}", data).fit(cov_type='HC3')
        lo, hi = r.conf_int().loc['log_ratio']
        rows.append(dict(spec=name, slope=r.params.log_ratio, lo=lo, hi=hi, p=r.pvalues.log_ratio, r2=r.rsquared, nobs=len(data)))
    return rows


def main():
    d = load(); T, C, Rg, L, S, B = [], [], [], [], [], []
    for est in ('aims', 'tbaem'):
        g = d[d.estimator == est]
        for y in OUTCOMES:
            t, c, r = fit(g, y)
            T += [dict(estimator=est, outcome=y, **x) for x in t]; C += [dict(estimator=est, outcome=y, **x) for x in c]
            Rg += [dict(estimator=est, outcome=y, **x) for x in r]; L.append(dict(estimator=est, outcome=y, **linearity(g, y)))
            S.append(selection(g, y).assign(estimator=est, outcome=y)); B += [dict(estimator=est, outcome=y, **x) for x in robustness(g, y)]
    for name, rows in [('factor_tests', T), ('coefficients', C), ('range_effects', Rg), ('linearity', L), ('np_robustness', B)]:
        pd.DataFrame(rows).to_csv(OUT / f'main_{name}.csv', index=False)
    S = pd.concat(S); S.to_csv(OUT / 'main_model_selection.csv', index=False)
    total = S[S.outcome.isin(PRIMARY)].groupby('model', sort=False).agg(bic=('bic', 'sum'), monotone=('monotone', 'min'))
    print('summed BIC over primary outcomes x estimators\n', (total.assign(d_bic=total.bic - total.bic.min())).round(1).to_string())
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    tt = pd.DataFrame(T).merge(pd.DataFrame(Rg), on=['estimator', 'outcome', 'factor'], how='right')
    print(tt[['estimator', 'outcome', 'factor', 'eta2', 'p_hc3', 'contrast', 'effect', 'lo', 'hi', 'p', 'r2']].round(4).to_string())
    print(pd.DataFrame(L).round(4).to_string())
    print(S.round(4).to_string()); print(pd.DataFrame(B).round(4).to_string())
    print(pd.DataFrame(C).query("term in ['log_ratio','log_p','inv_p','ecv_drop','exposed_pct','Intercept']").round(4).to_string())


if __name__ == '__main__':
    main()
