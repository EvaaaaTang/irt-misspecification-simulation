# Changes since the original simulation (commit 45d1831)

This branch adds a missingness factor, short benchmarks (p = 20, 50), extra replications of the n × p grid, and a regression analysis that treats the numeric factors as continuous trends. Results are written up in [What drives IRT estimation error: regression results](https://claude.ai/artifact/K6jnj76FbQ3KVngn1hX6RY).

`sim.conditions()` with no arguments still returns the original 1,280 conditions, and they generate byte-identical response matrices. Every change below is additive.

## Simulation code

### `simulation_design.py`

- **Missingness factor.** `Condition` gains `missingness` (`'none'`, `'mcar'`, `'mar'`, `'refusal'`; default `'none'`), and `conditions(missingness=...)` crosses it with the original design (5,120 conditions with all four).
  - Every non-`'none'` mechanism targets an expected 10% of cells (`MISSING_RATE`).
  - **MCAR:** each cell is missing with probability 0.10.
  - **MAR:** a cell is missing with probability `expit(c + 1·(g_i + B_j))`. Here g is standardized capability, and B is difficulty standardized by the item bank's own mean and SD (`difficulty_z`), so both terms have SD 1.
  - **Refusal (MNAR):** the same propensity, applied only to correct responses.
  - `missing_intercept` solves for c once per capability × item population, on the clean unidimensional generator, so every n/p/ECV/contamination cell uses the same propensity surface.
  - `missing_mask` draws on its own random stream (80), so the response matrices are unchanged. If a system or item would be entirely missing, it restores that row's or column's first cell.
- **Generated data.** `generate()` returns `Y` with missing cells as NaN, `Y_full` (the unmasked post-contamination responses) and `missing`. Missingness acts after contamination.
- **Short benchmarks.** `SHORT_P_LEVELS = (20, 50)` are accepted by `Condition`. Item draws stay prefixes of the p = 1,000 streams, so short tests are nested in longer ones.
- **Hashes.** `matrix_digest` hashes the observed matrix with missing cells coded 255. It equals the old `digest(Y)` when nothing is missing, so existing caches still validate.
- **Estimation with missing cells.**
  - AIMS starting values and both estimators' log likelihoods use only observed cells (`nansum`).
  - In `metrics()`, in-sample Brier and log loss use observed cells only.
  - Saturation counts use observed cells only.
  - New outputs `missing_rate` and `missing_rate_among_correct`.
- **Smoke test.** `generation_smoke` now checks `Y_full` and confirms that the default conditions have no missing cells.

### `src/aims_estimator.py`

- NaN cells are dropped from the observation list, so they are omitted from the AIMS likelihood. Log likelihoods use `nansum`.

### `expanded_irt_simulation.ipynb`

- New section 5b describes the missingness mechanisms and tabulates realized missingness by mechanism and capability quartile.

### `README.md`

- Documents the missingness factor, the single-replication runner and analysis, and links here.

## New runners

| Script | What it runs | Output |
| --- | --- | --- |
| `run_missingness_study.py` | One replication of all 5,120 conditions (with missingness) × both estimators. Parallel, resumable, shuffled order. | `outputs/missingness_1rep` |
| `run_np_grid.py` | 20 replications of the clean real-world n × p cells (real-world capability and items, ECV 1, no contamination, no missingness). | `outputs/np_grid_20rep` |
| `run_short_p.py` | p = 20, 50: one replication of every condition, plus 20 replications of the n × p grid. `--missingness mar` and `--p-levels` reuse it for the MAR runs. | `outputs/short_p_1rep`, `outputs/np_grid_20rep`, `outputs/mar_bstd_1rep` |

The main factorial runs each factor combination once. Only the n × p grid is replicated (20 times per cell).

## New analyses

Run in this order. `analyze_main.py` is the current model. The others are earlier steps, kept because the doc cites some of their results.

| Script | Purpose | Status |
| --- | --- | --- |
| `analyze_missingness_study.py` | Loads `summary.json` files. Main-effects OLS with every factor categorical (all four mechanisms). Also used as a library by the others. | First pass |
| `analyze_short_p.py` | Adds p = 20, 50 and the none/MAR data (`--mar-bstd` builds `outputs/mar_bstd_1rep/analysis/case_summaries_none_mar.csv`, the data for every later regression). Same all-categorical model, fit per estimator. Summarizes the n × p grid. | First pass; builds the data |
| `analyze_continuous.py` | Enters log n, log p, ECV and contamination as continuous terms and tests each against categories. | Exploratory |
| `analyze_np_ratio.py` | Compares n/p as a ratio against separate n and p. | Exploratory |
| `analyze_np_interaction.py` | n × p interaction tests, including a hinge at n = p. The doc no longer reports the hinge. | Exploratory |
| `analyze_main.py` | **Current model** (below), model selection and robustness checks. | Current |
| `analyze_p_vs_np.py` | The current model with and without log₂(n/p). | Current |

## The regression model

**Original** (`regress()` in `analyze_short_p.py`):

```
y ~ C(n) + C(p) + C(capability) + C(item_population) + C(ecv) + C(contamination) + C(missingness)
```

**Current** (`analyze_main.py`), fit separately per outcome and estimator on 3,840 fits each, with HC3 robust SEs:

```
y ~ log2(n/p) + log2(p/100) + 100/p + (1 - ECV)/0.1 + exposed_pct + C(capability) + C(item_population) + C(missingness)
```

| Factor | Original | Current |
| --- | --- | --- |
| ECV | categorical | continuous, linear per 0.1 drop |
| Contamination | categorical | continuous, % of cells exposed (0, 1, 3, 3, 9) |
| Test length (p) | categorical | continuous: log p + 1/p |
| Systems (n) | categorical | only through log₂(n/p) |
| n–p relationship | not modeled | one slope on log₂(n/p) |
| Capability, item population, missingness | categorical | categorical (two levels each) |
| Interactions | none | none |

**How the test-length form was chosen** (`main_model_selection.csv`). Ten candidate forms were scored against these criteria, in order:

1. Continuous terms, with the n–p relationship as one slope.
2. Controls for test length.
3. The fitted test-length curve never reverses between 20 and 1,000 items.
4. Lowest BIC, summed over capability RMSE and rank correlation for both estimators.
5. The n/p slope is stable across specifications (`main_np_robustness.csv`).

A leave-one-(n, p)-cell-out prediction error is reported as an extra check.

How the candidates did:

- **log p + (log p)²:** fails criterion 3. It predicts TBAEM's RMSE rising after about 400 items.
- **log p + 1/√p:** also fails criterion 3.
- **log p + 1/p:** the best two-term form that passes.

The n/p slope is the same under every form that includes log p, because n and p are uncorrelated in the balanced design.

**Partial η².** Computed by dropping each factor's terms, rather than from type-II ANOVA rows, because p's effect spans two terms.

**Range effects.** Each factor's signed effect over its design range. Test length is computed as 20 → 1,000 items for the same systems, which moves log p, 1/p and log₂(n/p) together.

## Outputs

`outputs/` is gitignored (about 280 MB). The analysis tables cited in the doc are in `outputs/mar_bstd_1rep/analysis/`:

- `main_*.csv`, from `analyze_main.py` and `analyze_p_vs_np.py`.
- `np_*.csv`, from `analyze_np_interaction.py`.
- `continuous_*.csv`, from `analyze_continuous.py`.
- `../../short_p_1rep/analysis/grid_all_p.csv`, the n × p grid.

New figures in `figures/missingness_*.png` come from `analyze_missingness_study.py`.
