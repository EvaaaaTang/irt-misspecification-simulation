"""Parallel, resumable single-replication run of the full design plus missingness.

Usage: .venv/bin/python run_missingness_study.py OUT_DIR [--workers 7] [--replications 1]

Each (condition, replication, estimator) case is written by simulation_design.case,
which skips cases whose summary.json already exists, so the run can be restarted.
Cases are shuffled with a fixed seed so partial results stay balanced across factors.
"""
import argparse, json, os, sys, time, traceback
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

# One thread per worker for torch, jax/XLA, and BLAS.
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def work(job):
    import warnings
    warnings.filterwarnings('ignore')
    import simulation_design as sim
    condition, replication, estimator, out, starts = job
    c = sim.Condition(**condition)
    t = time.monotonic()
    try:
        sim.case(c, replication, estimator, out, starts=starts)
        return dict(name=c.name, estimator=estimator, ok=True, seconds=time.monotonic() - t)
    except Exception:
        return dict(name=c.name, estimator=estimator, ok=False, seconds=time.monotonic() - t,
                    error=traceback.format_exc(limit=2))


def main():
    import numpy as np
    import simulation_design as sim
    parser = argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--replications', type=int, default=1)
    parser.add_argument('--starts', type=int, default=1)
    parser.add_argument('--estimators', default='aims,tbaem')
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    estimators = args.estimators.split(',')
    selected = sim.conditions(missingness=sim.MISSINGNESS)
    jobs = [(asdict(c), rep, est, str(out), args.starts)
            for rep in range(args.replications) for c in selected for est in estimators]
    order = np.random.default_rng(sim.MASTER_SEED).permutation(len(jobs))
    jobs = [jobs[i] for i in order]
    sim.atomic_json(out / 'manifest.json', dict(
        master_seed=sim.MASTER_SEED, bank_seed=sim.BANK_SEED, replications=args.replications,
        n_conditions=len(selected), missingness=list(sim.MISSINGNESS), missing_rate=sim.MISSING_RATE,
        missing_slope=sim.MISSING_SLOPE, estimators=estimators, starts=args.starts,
        epochs=6000, max_iterations=1000, total_jobs=len(jobs)))
    done = failed = 0; t = time.monotonic()
    with get_context('spawn').Pool(args.workers, maxtasksperchild=50) as pool, \
            open(out / 'job_log.jsonl', 'a') as log:
        for result in pool.imap_unordered(work, jobs):
            done += 1; failed += not result['ok']
            log.write(json.dumps(result) + '\n'); log.flush()
            if done % 25 == 0 or done == len(jobs):
                elapsed = time.monotonic() - t
                sim.atomic_json(out / 'progress.json', dict(
                    completed=done, failed=failed, total=len(jobs), elapsed_seconds=elapsed,
                    eta_hours=elapsed / done * (len(jobs) - done) / 3600))


if __name__ == '__main__':
    main()
