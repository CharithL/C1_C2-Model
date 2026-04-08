#!/usr/bin/env python3
"""
Run the hybrid C1/C2 + LLM cognitive architecture.

Usage:
  python run_hybrid.py --level 2 --steps 200 --seed 0
  python run_hybrid.py --level 1 --steps 200 --seed 0 --no-llm
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from src.environment import CausalBoxV2
from src.rules import generate_level
from src.hybrid.cognitive_loop import CognitiveLoop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', type=int, default=2,
                        help='Rule complexity level (1-5)')
    parser.add_argument('--steps', type=int, default=200, help='Number of steps')
    parser.add_argument('--cells', type=int, default=8,
                        help='Number of cells (flat 1D, default 8)')
    parser.add_argument('--analysis-interval', type=int, default=50,
                        help='How often error analyzer runs')
    parser.add_argument('--model', type=str, default='gemma4:latest',
                        help='Ollama model name')
    parser.add_argument('--no-llm', action='store_true',
                        help='Disable LLM reasoning (mechanistic only)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()

    verbose = not args.quiet

    print("=" * 60)
    print("  Hybrid C1/C2 + LLM Cognitive Architecture")
    print("=" * 60)
    print(f"  Level: {args.level} | Steps: {args.steps} | Cells: {args.cells}")
    print(f"  LLM: {'DISABLED' if args.no_llm else args.model}")
    print(f"  Analysis interval: {args.analysis_interval}")
    print(f"  Seed: {args.seed}")
    print()

    # Generate rules (parameterized by num_cells)
    rules, confusion_tests = generate_level(args.level, seed=args.seed,
                                            num_cells=args.cells)

    # ----- DEBUG: verify cell indices are in valid range -----
    print(f"  DEBUG: Rule conditions raw: {rules[0].conditions}")
    print(f"  DEBUG: Cells in rule: {list(rules[0].conditions.values())}")
    print(f"  DEBUG: Effects cells: {list(rules[0].effects.get('color_changes', {}).keys())}")
    print(f"  DEBUG: num_cells={args.cells}, valid range: 0-{args.cells-1}")
    print()

    # Assert all rule cells are in valid range
    def _iter_rule_cells(rule):
        for v in rule.conditions.values():
            yield v
        for k in rule.effects.get('color_changes', {}).keys():
            yield k

    for rule in rules:
        for c in _iter_rule_cells(rule):
            if not (isinstance(c, (int, np.integer)) and 0 <= c < args.cells):
                raise ValueError(
                    f"Rule cell {c!r} out of range for num_cells={args.cells}. "
                    f"Rule: {rule}"
                )

    print(f"  Rule type: {rules[0].rule_type} (Level {rules[0].level})")
    print(f"  Rule conditions: {rules[0].conditions}")
    print(f"  Rule effects: {rules[0].effects}")
    print()
    for test in confusion_tests:
        print(f"  [{test.test_type}] {test.question}")
        print(f"    test_action={test.test_action}, prev_cell={test.prev_cell}, "
              f"target_cells={test.target_cells}")
        print(f"    Correct: {test.correct_answer}, "
              f"Correlational: {test.correlational_answer}")
    print()

    # Create environment (parameterized by num_cells)
    env = CausalBoxV2(rules, seed=args.seed, num_cells=args.cells)

    # Run cognitive loop
    loop = CognitiveLoop(
        env,
        num_cells=args.cells,
        analysis_interval=args.analysis_interval,
        model=args.model,
        llm_enabled=not args.no_llm,
    )

    start_time = time.time()
    report = loop.run(args.steps, verbose=verbose)
    elapsed = time.time() - start_time

    # Print report
    print()
    print("=" * 60)
    print("  FINAL REPORT")
    print("=" * 60)
    print(f"  Steps: {report['steps']}")
    print(f"  LLM calls: {report['llm_calls']}")
    print(f"  Expansions: {[e['type'] for e in report['expansions']]}")
    print(f"  Active representations: {report['active_representations']}")
    print(f"  Hypotheses generated: {report['hypotheses_generated']}")
    print(f"  Hypotheses tested: {report['hypotheses_tested']}")
    print(f"  Final error rate: {report['final_error_rate']:.1%}")
    print(f"  Wall time: {elapsed:.1f}s")

    # DIAGNOSTIC: rule firing counts
    print()
    print(f"  RULE FIRING COUNTS (during training):")
    print(f"    Total rule firings: {report['rule_fire_count']} / {report['steps']} steps "
          f"({report['rule_fire_count'] / max(1, report['steps']):.1%})")
    if report['rule_fire_by_desc']:
        for desc, count in sorted(report['rule_fire_by_desc'].items(),
                                  key=lambda x: -x[1]):
            print(f"    {count:>4d}x  {desc}")
    else:
        print(f"    (no rules fired -- check rule generator / exploration)")

    # DIAGNOSTIC: all LLM expansion responses
    print()
    print(f"  LLM EXPANSION RESPONSES ({len(report['llm_expansion_responses'])} total):")
    for i, r in enumerate(report['llm_expansion_responses']):
        accepted = "ACCEPTED" if r['accepted'] else "rejected"
        raw = r['raw']
        if isinstance(raw, dict):
            if 'parse_error' in raw:
                raw_str = f"parse_error: {raw.get('raw', '')[:150]}"
            else:
                raw_str = json.dumps(raw)
        else:
            raw_str = str(raw)[:200]
        print(f"    [{i+1}] Step {r['step']} [{accepted}]: {raw_str}")

    # Counterfactual reasoning test
    if not args.no_llm:
        print()
        print("  COUNTERFACTUAL REASONING TEST:")
        for test in confusion_tests:
            answer = loop.get_llm_counterfactual(test.question)
            print(f"\n    Q: {test.question}")
            print(f"    A: {answer[:300]}")
            print(f"    Correct: {test.correct_answer}")

    # Save results
    os.makedirs("results", exist_ok=True)
    results_path = f"results/hybrid_L{args.level}_S{args.steps}_{args.seed}.json"
    with open(results_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Results saved: {results_path}")


if __name__ == '__main__':
    main()
