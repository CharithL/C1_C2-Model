#!/usr/bin/env python3
"""
C1/C2 V2: Pearl's Causal Hierarchy — 5 levels, intervention vs observation.

Usage:
  python run_v2.py --levels 1 2 3 4 5 --steps 200 --seeds 50
"""

import argparse, sys, os, json
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.environment_v2 import CausalBoxV2
from src.rules_v2 import generate_level
from src.metrics_v2 import evaluate_confusion_tests
from src.agents.c1c2_agent_v2 import C1C2AgentV2
from src.agents.uniform_agent_v2 import UniformAgentV2
from src.agents.llm_baseline_v2 import LLMBaselineV2

LEVEL_NAMES = {
    1: "Common Cause",
    2: "Order Matters",
    3: "Indep. Sufficiency",
    4: "Interaction (AND)",
    5: "Suppression (XOR)",
}


def run_level(level, num_train_steps=200, num_seeds=50, verbose=False):
    all_results = {'c1c2': [], 'uniform': [], 'llm': []}

    for seed in range(num_seeds):
        rules, tests = generate_level(level, seed=seed * 100)
        env = CausalBoxV2(rules, seed=seed)

        # Train C1/C2
        c1c2 = C1C2AgentV2()
        env.reset()
        for _ in range(num_train_steps):
            cell = c1c2.select_action()
            ns, info = env.step(cell)
            c1c2.learn(info['state_before'], cell, ns)
        c1c2_log = env.get_text_log()

        # Train Uniform
        uniform = UniformAgentV2()
        env.reset()
        for _ in range(num_train_steps):
            cell = uniform.select_action()
            ns, info = env.step(cell)
            uniform.learn(info['state_before'], cell, ns)

        # LLM baseline
        llm = LLMBaselineV2()
        llm.train_from_log(c1c2_log)

        # Evaluate
        env.reset()
        results = evaluate_confusion_tests(
            env, tests,
            agents={'c1c2': c1c2, 'uniform': uniform, 'llm': llm},
            text_log=c1c2_log
        )
        for name, r in results.items():
            all_results[name].append(r)

        if verbose and seed < 3:
            print(f"  Seed {seed}:", end="")
            for name in ['llm', 'uniform', 'c1c2']:
                r = results[name]
                print(f"  {name}:p={r['positive_acc']:.0%}/n={r['negative_acc']:.0%}", end="")
            print()

    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--levels', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--steps', type=int, nargs='+', default=[200])
    parser.add_argument('--seeds', type=int, default=50)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    print("=" * 72)
    print("  Pearl's Causal Hierarchy: Intervention vs Observation")
    print("=" * 72)
    print(f"  Steps: {args.steps} | Seeds: {args.seeds} | Levels: {args.levels}\n")

    all_data = {}

    for step_budget in args.steps:
        print(f"\n  Step budget: {step_budget}")
        print(f"  {'Level':>5}  {'Name':<22} {'C1/C2':>7} {'Uniform':>8} {'LLM':>6} {'Interv.Adv':>11}")
        print(f"  {'-'*62}")

        for level in args.levels:
            res = run_level(level, step_budget, args.seeds, args.verbose)
            all_data[(level, step_budget)] = res

            c1c2_c = np.mean([r['causal_acc'] for r in res['c1c2']])
            uni_c  = np.mean([r['causal_acc'] for r in res['uniform']])
            llm_c  = np.mean([r['causal_acc'] for r in res['llm']])
            interv = (c1c2_c + uni_c) / 2 - llm_c

            name = LEVEL_NAMES.get(level, f"Level {level}")
            print(f"  {level:>5}  {name:<22} {c1c2_c:>7.0%} {uni_c:>8.0%} {llm_c:>6.0%} {interv:>+11.0%}")

        # Aggregate
        print(f"  {'-'*62}")
        mean_c1c2 = np.mean([np.mean([r['causal_acc'] for r in all_data[(l, step_budget)]['c1c2']]) for l in args.levels])
        mean_uni  = np.mean([np.mean([r['causal_acc'] for r in all_data[(l, step_budget)]['uniform']]) for l in args.levels])
        mean_llm  = np.mean([np.mean([r['causal_acc'] for r in all_data[(l, step_budget)]['llm']]) for l in args.levels])
        mean_adv  = (mean_c1c2 + mean_uni) / 2 - mean_llm
        print(f"  {'':>5}  {'MEAN':<22} {mean_c1c2:>7.0%} {mean_uni:>8.0%} {mean_llm:>6.0%} {mean_adv:>+11.0%}")

    # Detailed breakdown
    print(f"\n{'='*72}")
    print(f"  DETAILED BREAKDOWN (positive / negative / causal)")
    print(f"{'='*72}")
    for step_budget in args.steps:
        for level in args.levels:
            res = all_data[(level, step_budget)]
            name = LEVEL_NAMES.get(level, f"Level {level}")
            print(f"\n  L{level} {name} @ {step_budget} steps:")
            for ag in ['llm', 'uniform', 'c1c2']:
                p = np.mean([r['positive_acc'] for r in res[ag]])
                n = np.mean([r['negative_acc'] for r in res[ag]])
                c = np.mean([r['causal_acc'] for r in res[ag]])
                print(f"    {ag:>10}: pos={p:.0%}  neg={n:.0%}  causal={c:.0%}")

    # Verdict
    print(f"\n{'='*72}")
    all_advs = []
    for step_budget in args.steps:
        for level in args.levels:
            res = all_data[(level, step_budget)]
            c1c2_c = np.mean([r['causal_acc'] for r in res['c1c2']])
            uni_c  = np.mean([r['causal_acc'] for r in res['uniform']])
            llm_c  = np.mean([r['causal_acc'] for r in res['llm']])
            all_advs.append((c1c2_c + uni_c) / 2 - llm_c)
    mean_adv = np.mean(all_advs)
    verdict = "PASS" if mean_adv > 0.50 else "FAIL"
    print(f"  [{verdict}] Mean intervention advantage: {mean_adv:+.0%}  (target >50pp)")
    print(f"{'='*72}")

    # Save
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fp = f"results/pearl_hierarchy_{ts}.json"
    serial = {}
    for (lv, st), agents in all_data.items():
        key = f"L{lv}_S{st}"
        serial[key] = {}
        for nm, runs in agents.items():
            serial[key][nm] = [{k: (float(v) if isinstance(v, (np.floating,)) else v)
                                for k, v in r.items()} for r in runs]
    with open(fp, 'w') as f:
        json.dump(serial, f, indent=2)
    print(f"  Saved: {fp}")


if __name__ == '__main__':
    main()
