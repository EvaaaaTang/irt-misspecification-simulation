"""Follow-up with short benchmarks (p = 20, 50), so some conditions have n > p.

Runs (1) one replication of every condition at the short p levels, no missingness, into
FACTORIAL_OUT, matching the main single-replication factorial; and (2) 20 replications of
the clean real-world n×p cells at the short p levels into GRID_OUT, matching run_np_grid.py.

Usage: .venv/bin/python run_short_p.py [--factorial-out outputs/short_p_1rep]
                                       [--grid-out outputs/np_grid_20rep] [--workers 7]
                                       [--estimators aims,tbaem] [--missingness mar] [--replications 0]
                                       [--p-levels 20,50,100,250,500,1000]
"""
import argparse, json, sys, time
from dataclasses import asdict
from itertools import product
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_missingness_study import work  # also pins one thread per worker


def main():
    import numpy as np
    import simulation_design as sim
    parser = argparse.ArgumentParser()
    parser.add_argument('--factorial-out', default='outputs/short_p_1rep')
    parser.add_argument('--grid-out', default='outputs/np_grid_20rep')
    parser.add_argument('--replications', type=int, default=20)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--estimators', default='aims')
    parser.add_argument('--missingness', default='none', help='mechanism for the factorial part; the grid always uses none')
    parser.add_argument('--p-levels', default=','.join(map(str, sim.SHORT_P_LEVELS)), help='p levels for the factorial part')
    args = parser.parse_args()
    factorial = [sim.Condition(n, p, t, b, e, r, q) for n, p, t, b, e, (r, q) in product(
        sim.N_LEVELS, [int(p) for p in args.p_levels.split(',')], ('normal', 'stewart_kde'), ('kde', 'gaussian'), sim.ECV_LEVELS, sim.EXPOSURES)]
    factorial = [sim.Condition(**{**asdict(c), 'missingness': args.missingness}) for c in factorial]
    grid = [sim.Condition(n, p, 'stewart_kde', 'kde', 1.) for n in sim.N_LEVELS for p in sim.SHORT_P_LEVELS]
    estimators = args.estimators.split(',')
    jobs = [(asdict(c), 0, est, args.factorial_out, 1) for c in factorial for est in estimators]
    jobs += [(asdict(c), rep, est, args.grid_out, 1) for rep in range(args.replications) for c in grid for est in estimators]
    jobs = [jobs[i] for i in np.random.default_rng(sim.MASTER_SEED).permutation(len(jobs))]
    Path(args.factorial_out).mkdir(parents=True, exist_ok=True)
    progress = Path(args.factorial_out) / 'progress.json'
    done = failed = 0; t = time.monotonic()
    with get_context('spawn').Pool(args.workers, maxtasksperchild=50) as pool, \
            open(Path(args.factorial_out) / 'job_log.jsonl', 'a') as log:
        for result in pool.imap_unordered(work, jobs):
            done += 1; failed += not result['ok']
            log.write(json.dumps(result) + '\n'); log.flush()
            if done % 25 == 0 or done == len(jobs):
                elapsed = time.monotonic() - t
                sim.atomic_json(progress, dict(completed=done, failed=failed, total=len(jobs), elapsed_seconds=elapsed,
                                               eta_minutes=elapsed / done * (len(jobs) - done) / 60))


if __name__ == '__main__':
    main()
