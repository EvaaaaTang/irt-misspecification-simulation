# Expanded Stewart-anchored IRT simulation

Open **[expanded_irt_simulation.ipynb](expanded_irt_simulation.ipynb)**. It starts with source CSVs, explains each factor, builds frozen nested item banks, and checks all 1,280 generating conditions at replication IDs 0/1/99. The 100-replication production switch is off.

![Simulation design](figures/design.png)

## Design

- n: 10, 20, 40, 80.
- p: 100, 250, 500, 1000.
- Capability: N(0,1) or half-Scott Stewart KDE on the original scale.
- Item population: joint half-Scott KDE of (log a,b), or Gaussian with matching population mean/covariance.
- ECV: 1, .9, .7, .5, with seven specific domains.
- Exposure: clean plus 10/30% selected systems crossed with 10/30% selected items; intersections forced correct.
- Estimators: historical AIMS VI and the local TMLR TBAEM snapshot.
- Target: 100 replications per condition, or 128,000 generated datasets and 256,000 dataset–estimator analyses before restarts.

## Run

Install `requirements.txt` for the core lesson. Set this folder as the notebook working directory and Run All. It runs generator checks and reads recorded estimator checks; it does not refit or launch production by default.

For actual estimation, install `requirements-estimators.txt` in **Python 3.11** and select that environment as the kernel. Set `RUN_ESTIMATOR_SMOKE=True` to fit eight examples (two clean item-bank checks and two sample-size/bifactor/contamination corner checks, each with two estimators and three starts). Source files and fixed inputs are bundled; no absolute personal paths or runtime downloads are required.

The historical AIMS adapter uses tight item priors, revised initialization scales, and data-based dispersed starts. This is not a byte-for-byte replay of the source paper. TBAEM uses a Laplace posterior-moment iteration with explicit numerical status; a stable fixed point does not certify exact likelihood maximization. Versioned code and its original license are under `vendor/`.

## Scope and deliberate choices

The item distribution is pooled; source-domain parameter associations are not preserved. Domain labels are allocated proportionally and independently of parameter draws in both banks. This keeps the Gaussian population genuinely Gaussian rather than introducing a domain mixture. Realized finite banks need not have identical moments. They stay fixed across replications.

System/item samples are nested by prefix. Exposure priorities are paired, but exact fractional selection can change membership across n/p. Capabilities use population, not finite-sample, standardization. KDE and N(0,1) differ in location and spread as well as shape. Earlier fixed-theta production results are not KDE results.

The runner records raw-coordinate theta/item recovery, common-component item references, high-capability bands, exposed/protected system groups, conditional-mode plug-in probability metrics, saturation, restarts, and failures. In-sample Brier/log loss are not CV. Pooled production reports, Monte Carlo SEs, interval coverage, item-group/domain breakdowns, and posterior-predictive metrics are not implemented here. Audit unresolved and finite-only statuses before a full production run.

## Storage and verification

Only selected fitted parameter vectors, fixed source banks, seeds, code/configuration/runtime manifests, hashes, scalar summaries, and restart logs are written by the runner. Response/probability/exposure matrices remain transient. Resume rejects changed manifests. Failures remain counted. The notebook includes a regeneration example.

Source study: Stewart et al. (2026), Searching for “Harmful Refusal”: A Psychometric Audit of an AI Safety Benchmark. https://arxiv.org/abs/2610.12409

Research prototype: the included results are smoke tests, not the full 100-replication experiment. Executing the notebook does not launch production fitting or upload files automatically.
