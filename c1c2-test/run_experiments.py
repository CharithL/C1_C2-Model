#!/usr/bin/env python3
"""
C1/C2 Prediction-Error-Gated Causal Learning: Experiment Runner

Usage:
  python run_experiments.py --levels 1 2 3 --steps 200 --seeds 5
  python run_experiments.py --levels 4 5 6 7 --steps 500 --seeds 5
  python run_experiments.py  # Runs all levels with defaults
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.experiments import run_comparison, run_all_levels, summarize_results, save_results


def main():
    parser = argparse.ArgumentParser(
        description="C1/C2 vs Uniform vs LLM: Causal Learning Comparison"
    )
    parser.add_argument(
        '--levels', type=int, nargs='+', default=None,
        help='Rule complexity levels to test (1-7). Default: all.'
    )
    parser.add_argument(
        '--steps', type=int, default=200,
        help='Training steps per agent per seed. Default: 200.'
    )
    parser.add_argument(
        '--seeds', type=int, default=5,
        help='Number of random seeds per level. Default: 5.'
    )
    parser.add_argument(
        '--queries', type=int, default=50,
        help='Number of test queries per evaluation. Default: 50.'
    )
    parser.add_argument(
        '--rules', type=int, default=3,
        help='Number of causal rules per level. Default: 3.'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress per-step output.'
    )
    parser.add_argument(
        '--output', type=str, default='results',
        help='Output directory for results. Default: results/'
    )

    args = parser.parse_args()
    verbose = not args.quiet

    print("=" * 60)
    print("  C1/C2 Prediction-Error-Gated Causal Learning")
    print("  Three-Way Agent Comparison")
    print("=" * 60)
    print(f"  Steps: {args.steps} | Seeds: {args.seeds} | Queries: {args.queries}")

    if args.levels:
        print(f"  Levels: {args.levels}")
        results_by_level = {}
        for level in args.levels:
            print(f"\n{'='*60}")
            print(f"  COMPLEXITY LEVEL {level}")
            print(f"{'='*60}")
            results_by_level[level] = run_comparison(
                rule_level=level,
                num_rules=args.rules,
                num_train_steps=args.steps,
                num_test_queries=args.queries,
                num_seeds=args.seeds,
                verbose=verbose
            )
    else:
        print(f"  Levels: 1-7 (all)")
        results_by_level = run_all_levels(
            max_level=7,
            num_rules=args.rules,
            num_train_steps=args.steps,
            num_test_queries=args.queries,
            num_seeds=args.seeds,
            verbose=verbose
        )

    # Print summary
    summary = summarize_results(results_by_level)
    print(summary)

    # Save results
    filepath = save_results(results_by_level, output_dir=args.output)

    # Print success criteria check
    print("\n" + "=" * 60)
    print("  SUCCESS CRITERIA CHECK")
    print("=" * 60)
    _check_success_criteria(results_by_level)


def _check_success_criteria(results_by_level):
    """Check the 5 success criteria from the guide."""
    import numpy as np

    all_c1c2_accs = []
    all_uniform_accs = []
    all_llm_accs = []
    all_c1c2_cals = []

    for level, results in results_by_level.items():
        c1c2_acc = np.mean([r['accuracy'] for r in results['c1c2']])
        uni_acc = np.mean([r['accuracy'] for r in results['uniform']])
        llm_acc = np.mean([r['accuracy'] for r in results['llm']])
        c1c2_cal = np.mean([r['calibration'] for r in results['c1c2']])

        all_c1c2_accs.append((level, c1c2_acc))
        all_uniform_accs.append((level, uni_acc))
        all_llm_accs.append((level, llm_acc))
        all_c1c2_cals.append((level, c1c2_cal))

    # Criterion 1: C1/C2 > Uniform on ALL levels
    c1c2_wins_all = all(
        c1c2 > uni
        for (_, c1c2), (_, uni) in zip(all_c1c2_accs, all_uniform_accs)
    )
    status1 = "PASS" if c1c2_wins_all else "FAIL"
    print(f"  [{status1}] Criterion 1: C1/C2 > Uniform on all levels")

    # Criterion 2: C1/C2 >> LLM on Levels 3+
    level3_plus = [
        (c1c2, llm)
        for (lev, c1c2), (_, llm) in zip(all_c1c2_accs, all_llm_accs)
        if lev >= 3
    ]
    if level3_plus:
        c1c2_much_better = all(c1c2 > llm + 0.1 for c1c2, llm in level3_plus)
    else:
        c1c2_much_better = False
    status2 = "PASS" if c1c2_much_better else "FAIL"
    print(f"  [{status2}] Criterion 2: C1/C2 >> LLM on Levels 3+")

    # Criterion 4: C1/C2 calibration > 0.3
    mean_cal = np.mean([cal for _, cal in all_c1c2_cals])
    status4 = "PASS" if mean_cal > 0.3 else "FAIL"
    print(f"  [{status4}] Criterion 4: C1/C2 mean calibration = {mean_cal:.3f} (target > 0.3)")

    print()


if __name__ == '__main__':
    main()
