#!/usr/bin/env python
"""CLI entry point: python run_experiment.py [--rounds 30] [--seeds 42 52 62 72 82] ..."""
import argparse
from heteroflow.config import Config
from heteroflow.pipeline import run_all
from heteroflow.report import write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=Config.csv_path)
    ap.add_argument("--out", default="results")
    ap.add_argument("--rounds", type=int, default=Config.rounds)
    ap.add_argument("--sample-size", type=int, default=Config.sample_size)
    ap.add_argument("--opt-steps", type=int, default=Config.opt_steps)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 52, 62, 72, 82])
    a = ap.parse_args()
    cfg = Config(csv_path=a.csv, out_dir=a.out, rounds=a.rounds, sample_size=a.sample_size,
                 opt_steps=a.opt_steps, seeds=a.seeds)
    out = run_all(cfg)
    write_report(out, cfg.out_dir)
    print("done; see", cfg.out_dir)


if __name__ == "__main__":
    main()
