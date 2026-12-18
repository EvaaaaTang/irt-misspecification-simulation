"""Extra replications of the clean real-world n×p grid (no missingness, Stewart KDE
capabilities, KDE items, ECV 1, no contamination). Reuses the main run's per-case cache.

Usage: .venv/bin/python run_np_grid.py OUT_DIR [--replications 20] [--workers 7]
"""
import argparse, sys
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_missingness_study import work  # also pins one thread per worker


def main():
    import simulation_design as sim
    parser = argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--replications', type=int, default=20)
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    grid = [sim.Condition(n, p, 'stewart_kde', 'kde', 1.) for n in sim.N_LEVELS for p in sim.P_LEVELS]
    jobs = [(asdict(c), rep, est, args.out, 1) for rep in range(args.replications) for c in grid for est in ('aims', 'tbaem')]
    with get_context('spawn').Pool(args.workers) as pool:
        for done, result in enumerate(pool.imap_unordered(work, jobs), 1):
            print(done, len(jobs), result['ok'], flush=True)


if __name__ == '__main__':
    main()
