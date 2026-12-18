"""Main-effects analysis of the missingness-expanded simulation.

Usage: .venv/bin/python analyze_missingness_study.py OUT_DIR

Reads every summary.json under OUT_DIR, fits main-effects OLS regressions of
estimation error on the seven generating factors plus estimator (no interactions,
as agreed on Dec 11), and writes tables to OUT_DIR/analysis and figures to figures/.
The regressions are exploratory: errors are not homoscedastic across n/p, so
coefficients get HC3 standard errors and variance shares come from type-II sums of squares.
"""
import json, sys, warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import simulation_design as sim

warnings.filterwarnings('ignore')
FACTORS = ['n', 'p', 'capability', 'item_population', 'ecv', 'contamination', 'missingness', 'estimator']
REFERENCE = dict(n=10, p=100, capability='normal', item_population='kde', ecv=1.0,
                 contamination='0x0', missingness='none', estimator='aims')
OUTCOMES = {
    'theta_rmse': 'Capability RMSE',
    'theta_spearman': 'Capability rank correlation (Spearman)',
    'theta_bias': 'Capability bias',
    'top_bias': 'Bias for top-quartile systems',
    'b_common_rmse': 'Difficulty RMSE (common-factor target)',
    'a_common_rmse': 'Discrimination RMSE (common-factor target)',
}
LEVEL_ORDER = dict(n=sim.N_LEVELS, p=sim.P_LEVELS, capability=['normal', 'stewart_kde'],
                   item_population=['kde', 'gaussian'], ecv=sorted(sim.ECV_LEVELS, reverse=True),
                   contamination=['0x0', '10x10', '10x30', '30x10', '30x30'],
                   missingness=list(sim.MISSINGNESS), estimator=['aims', 'tbaem'])
MISSING_COLORS = {'none': '#6b7280', 'mcar': '#2563eb', 'mar': '#d97706', 'refusal': '#dc2626'}


def load(out):
    rows = []
    for path in sorted(Path(out).glob('*/rep*/summary.json')):
        s = json.loads(path.read_text()); c = s.pop('condition')
        c['contamination'] = f"{round(100 * c.pop('selected_system_fraction'))}x{round(100 * c.pop('selected_item_fraction'))}"
        c['capability'] = c.pop('capability_source')
        c.setdefault('missingness', 'none')
        rows.append(dict(**c, **s, path=str(path.parent)))
    frame = pd.DataFrame(rows)
    failures = [json.loads(p.read_text()) for p in Path(out).glob('*/rep*/failure.json')
                if not (p.parent / 'summary.json').exists()]
    return frame, failures


def per_system_errors(frame):
    """Regenerate true capabilities and pair them with saved estimates."""
    records = []
    for row in frame.itertuples():
        c = sim.Condition(row.n, row.p, row.capability, row.item_population, row.ecv,
                          *(int(x) / 100 for x in row.contamination.split('x')), row.missingness)
        theta = sim.generate(c, row.replication)['theta']
        theta_hat = np.load(Path(row.path) / 'selected_parameters.npz')['theta_hat']
        # Standardize truth within its generating population so both capability sources share an axis.
        mu, s = (0., 1.) if row.capability == 'normal' else (sim.CAPABILITY_MEAN, sim.CAPABILITY_SD)
        quartile = np.searchsorted(np.quantile(theta, [.25, .5, .75]), theta)
        for i, (t, th, q) in enumerate(zip(theta, theta_hat, quartile)):
            records.append((row.Index, row.estimator, row.missingness, row.n, row.p, row.capability, row.item_population,
                            row.ecv, row.contamination, i, (t - mu) / s, th - t, q))
    return pd.DataFrame(records, columns=['case', 'estimator', 'missingness', 'n', 'p', 'capability', 'item_population',
                                          'ecv', 'contamination', 'system', 'z_true', 'error', 'quartile'])


def formula(outcome, estimators):
    terms = [f"C({f}, Treatment({REFERENCE[f]!r}))" for f in FACTORS if f != 'estimator' or len(estimators) > 1]
    return f"{outcome} ~ " + ' + '.join(terms)


def regressions(frame, out):
    coefficient_rows, share_rows = [], []
    for scope, data in [('pooled', frame)] + [(e, frame[frame.estimator == e]) for e in sorted(frame.estimator.unique())]:
        for outcome in OUTCOMES:
            d = data.dropna(subset=[outcome])
            if len(d) < 50: continue
            f = formula(outcome, d.estimator.unique())
            model = smf.ols(f, d).fit()
            robust = model.get_robustcov_results('HC3')
            for name, coef, se, pval in zip(model.params.index, robust.params, robust.bse, robust.pvalues):
                coefficient_rows.append(dict(scope=scope, outcome=outcome, term=name, coef=coef, se_hc3=se, p_hc3=pval,
                                             r2=model.rsquared, n_obs=int(model.nobs)))
            table = anova_lm(model, typ=2)
            total = table.sum_sq.sum()
            for term, ss in table.sum_sq.items():
                share_rows.append(dict(scope=scope, outcome=outcome, factor=clean_term(term), share_of_ss=ss / total,
                                       partial_eta2=ss / (ss + table.loc['Residual', 'sum_sq']) if term != 'Residual' else np.nan))
    coefficients, shares = pd.DataFrame(coefficient_rows), pd.DataFrame(share_rows)
    coefficients['term'] = coefficients.term.map(clean_coefficient)
    coefficients.to_csv(out / 'regression_coefficients.csv', index=False)
    shares.to_csv(out / 'variance_shares.csv', index=False)
    return coefficients, shares


def clean_term(term):
    return term.split(',')[0].removeprefix('C(') if term.startswith('C(') else term


def clean_coefficient(term):
    if not term.startswith('C('): return term
    return f"{clean_term(term)} = {term.split('[T.')[1].rstrip(']')}"


def marginal_means(frame, out):
    rows = []
    for factor in FACTORS:
        for (estimator, level), d in frame.groupby(['estimator', factor]):
            row = dict(factor=factor, level=str(level), estimator=estimator, cases=len(d))
            for outcome in OUTCOMES: row[outcome] = d[outcome].mean()
            rows.append(row)
    table = pd.DataFrame(rows); table.to_csv(out / 'marginal_means.csv', index=False)
    return table


def plot_main_effects(frame):
    fig, axes = plt.subplots(2, len(FACTORS) - 1, figsize=(17, 6), sharey='row', constrained_layout=True)
    for row, outcome in enumerate(['theta_rmse', 'theta_spearman']):
        for col, factor in enumerate(FACTORS[:-1]):
            ax = axes[row, col]
            for estimator, marker in [('aims', 'o'), ('tbaem', 's')]:
                d = frame[frame.estimator == estimator].groupby(factor)[outcome].agg(['mean', 'sem'])
                d = d.reindex([x for x in LEVEL_ORDER[factor] if x in d.index])
                x = np.arange(len(d))
                ax.errorbar(x, d['mean'], yerr=1.96 * d['sem'], marker=marker, capsize=2, label=estimator.upper())
                ax.set_xticks(x, [str(v) for v in d.index], rotation=45 if factor in ('contamination', 'missingness', 'capability') else 0, fontsize=8)
            if row == 0: ax.set_title(factor.replace('_', ' '))
            if col == 0: ax.set_ylabel(OUTCOMES[outcome])
            ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'Marginal means by factor ({len(frame):,} dataset–estimator fits; bars = 95% CI over the other factors)')
    fig.savefig(ROOT / 'figures/missingness_main_effects.png', dpi=150); plt.close(fig)


def plot_variance_shares(shares):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True, constrained_layout=True)
    for ax, scope in zip(axes, ['pooled', 'aims', 'tbaem']):
        d = shares[(shares.scope == scope) & (shares.factor != 'Residual')].pivot(index='factor', columns='outcome', values='partial_eta2')
        d = d.reindex([f for f in FACTORS if f in d.index])[[o for o in OUTCOMES if o in d.columns]]
        image = ax.imshow(d.to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(d.shape[1]), d.columns, rotation=40, ha='right', fontsize=8)
        ax.set_yticks(range(d.shape[0]), d.index)
        for (i, j), v in np.ndenumerate(d.to_numpy()):
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7, color='white' if v > .5 else 'black')
        ax.set_title(f'Partial η² — {scope}')
    fig.colorbar(image, ax=axes, shrink=.8)
    fig.savefig(ROOT / 'figures/missingness_variance_shares.png', dpi=150); plt.close(fig)


def plot_missingness_bias(systems):
    bins = np.linspace(-2.5, 2.5, 11); centers = (bins[1:] + bins[:-1]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    for ax, estimator in zip(axes, ['aims', 'tbaem']):
        d = systems[systems.estimator == estimator]
        none = d[d.missingness == 'none']
        for mechanism in LEVEL_ORDER['missingness']:
            m = d[d.missingness == mechanism]
            # Paired difference against the same case without missingness removes the
            # estimator's shared shrinkage, isolating what missingness adds.
            if mechanism == 'none':
                values = m.groupby(pd.cut(m.z_true, bins), observed=False).error.mean()
            else:
                # One-to-one pairing: same condition, same system, only missingness differs.
                key = ['n', 'p', 'capability', 'item_population', 'ecv', 'contamination', 'system']
                paired = m.merge(none[key + ['error']], on=key, suffixes=('', '_none'), validate='one_to_one')
                values = (paired.error - paired.error_none).groupby(pd.cut(paired.z_true, bins), observed=False).mean()
            style = dict(color=MISSING_COLORS[mechanism], marker='o', ms=3)
            ax.plot(centers, values.to_numpy(), label=mechanism if mechanism != 'none' else 'none (raw error)', ls='--' if mechanism == 'none' else '-', **style)
        ax.axhline(0, color='black', lw=.8)
        ax.set_title(estimator.upper()); ax.set_xlabel('True capability (population-standardized)')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('Added error in θ̂ vs. same data without missingness')
    axes[0].legend(fontsize=8)
    fig.suptitle('Where missingness moves capability estimates')
    fig.savefig(ROOT / 'figures/missingness_bias_by_capability.png', dpi=150); plt.close(fig)


def paired_bins(systems, out):
    bins = np.linspace(-2.5, 2.5, 11); none = systems[systems.missingness == 'none']
    key = ['estimator', 'n', 'p', 'capability', 'item_population', 'ecv', 'contamination', 'system']
    rows = []
    for mechanism in LEVEL_ORDER['missingness'][1:]:
        paired = systems[systems.missingness == mechanism].merge(none[key + ['error']], on=key, suffixes=('', '_none'), validate='one_to_one')
        for (estimator, interval), d in (paired.assign(added=paired.error - paired.error_none)
                                         .groupby(['estimator', pd.cut(paired.z_true, bins)], observed=True)):
            rows.append(dict(missingness=mechanism, estimator=estimator, z_mid=interval.mid, added_error=d.added.mean(), systems=len(d)))
    pd.DataFrame(rows).to_csv(out / 'added_error_by_capability.csv', index=False)


def main():
    out = Path(sys.argv[1]); analysis = out / 'analysis'; analysis.mkdir(exist_ok=True)
    frame, failures = load(out)
    systems = per_system_errors(frame)
    top = systems[systems.quartile == 3].groupby('case').error.mean()
    frame['top_bias'] = top.reindex(frame.index)
    frame.drop(columns='path').to_csv(analysis / 'case_summaries.csv', index=False)
    coefficients, shares = regressions(frame, analysis)
    means = marginal_means(frame, analysis)
    plot_main_effects(frame); plot_variance_shares(shares); plot_missingness_bias(systems); paired_bins(systems, analysis)
    status = dict(cases=len(frame), by_estimator=frame.estimator.value_counts().to_dict(), failures=len(failures),
                  unresolved=int(frame.unresolved.sum()),
                  numerical_status=frame.numerical_status.value_counts().to_dict(),
                  realized_missing_rate=frame.groupby('missingness').missing_rate.mean().to_dict(),
                  realized_missing_among_correct=frame.groupby('missingness').missing_rate_among_correct.mean().to_dict())
    sim.atomic_json(analysis / 'status.json', status)
    print(json.dumps(status, indent=2, default=str))


if __name__ == '__main__':
    main()
