"""
Run the three-way comparison:
  Agent 1 (LLM baseline) vs Agent 2 (Uniform RL) vs Agent 3 (C1/C2)

For each rule level (1-7):
  1. Generate random causal rules at that level
  2. Let each agent interact with the environment for N steps
  3. Test each agent's causal predictions on held-out interventions
  4. Record: prediction accuracy, causal discovery rate, calibration
"""

import numpy as np
import json
import os
from datetime import datetime
from .environment import CausalBox
from .rules import generate_rules
from .agents.c1c2_agent import C1C2Agent
from .agents.uniform_agent import UniformAgent
from .agents.llm_baseline import LLMBaseline
from .metrics import evaluate_causal_knowledge, compute_learning_curves


def run_comparison(
    rule_level: int,
    num_rules: int = 3,
    num_train_steps: int = 200,
    num_test_queries: int = 50,
    num_seeds: int = 5,
    verbose: bool = True
):
    """
    Run comparison at a specific rule complexity level.
    Returns dict of results per agent.
    """
    all_results = {'c1c2': [], 'uniform': [], 'llm': []}

    for seed in range(num_seeds):
        if verbose:
            print(f"\n--- Level {rule_level}, Seed {seed} ---")

        # Generate rules
        rules = generate_rules(rule_level, seed=seed * 100 + rule_level,
                               num_rules=num_rules)

        # Create environment
        env = CausalBox(rules, seed=seed)

        # ---- Train C1/C2 Agent ----
        if verbose:
            print("  Training C1/C2 agent...")
        c1c2 = C1C2Agent(base_lr=0.01, delta_threshold=0.005, hidden_dim=256)
        env.reset()
        for step in range(num_train_steps):
            state = env._get_observation()
            action = c1c2.select_action()
            row, col = action // 5, action % 5
            next_obs, info = env.step((row, col))
            c1c2.learn(state, action, next_obs)

        c1c2_stats = c1c2.get_stats()
        c1c2_text_log = env.get_text_log()

        # ---- Train Uniform Agent (same number of steps) ----
        if verbose:
            print("  Training Uniform agent...")
        uniform = UniformAgent(lr=0.01, hidden_dim=256)
        env.reset()
        for step in range(num_train_steps):
            state = env._get_observation()
            action = uniform.select_action()  # Random
            row, col = action // 5, action % 5
            next_obs, info = env.step((row, col))
            uniform.learn(state, action, next_obs)

        uniform_text_log = env.get_text_log()

        # ---- LLM Baseline (observe the C1/C2 agent's interactions) ----
        if verbose:
            print("  Setting up LLM baseline...")
        llm = LLMBaseline()
        # Give LLM the SAME data the C1/C2 agent saw
        llm.train_from_log(c1c2_text_log)

        # ---- Test all three agents ----
        if verbose:
            print("  Evaluating...")

        # Reset env to a fresh state for testing
        env.reset()

        test_results = evaluate_causal_knowledge(
            env, rules,
            agents={'c1c2': c1c2, 'uniform': uniform, 'llm': llm},
            text_log=c1c2_text_log,
            num_queries=num_test_queries,
            seed=seed + 1000
        )

        for agent_name, result in test_results.items():
            all_results[agent_name].append(result)

        if verbose:
            for name, result in test_results.items():
                acc = result['accuracy']
                cal = result['calibration']
                print(f"    {name:>10s}: accuracy={acc:.3f}, calibration={cal:.3f}")

            if c1c2_stats['c1_expansions'] > 0:
                print(f"    C1/C2 expansions: {c1c2_stats['c1_expansions']}")
            print(f"    C1/C2 mastered: {c1c2_stats['mastered_fraction']:.1%}")

    return all_results


def run_all_levels(max_level=7, **kwargs):
    """Run comparison across all complexity levels."""
    results_by_level = {}
    for level in range(1, max_level + 1):
        print(f"\n{'='*60}")
        print(f"  COMPLEXITY LEVEL {level}")
        print(f"{'='*60}")
        results_by_level[level] = run_comparison(level, **kwargs)
    return results_by_level


def summarize_results(results_by_level: dict) -> str:
    """Generate a human-readable summary table of results."""
    lines = []
    lines.append("\n" + "=" * 70)
    lines.append("  RESULTS SUMMARY")
    lines.append("=" * 70)
    lines.append(f"{'Level':>6s} | {'LLM Acc':>8s} | {'Uniform Acc':>11s} | {'C1/C2 Acc':>9s} | {'C1/C2 Cal':>9s}")
    lines.append("-" * 70)

    for level in sorted(results_by_level.keys()):
        results = results_by_level[level]

        llm_acc = np.mean([r['accuracy'] for r in results['llm']])
        uni_acc = np.mean([r['accuracy'] for r in results['uniform']])
        c1c2_acc = np.mean([r['accuracy'] for r in results['c1c2']])
        c1c2_cal = np.mean([r['calibration'] for r in results['c1c2']])

        lines.append(
            f"  {level:>4d} | {llm_acc:>8.1%} | {uni_acc:>11.1%} | "
            f"{c1c2_acc:>9.1%} | {c1c2_cal:>9.3f}"
        )

    lines.append("=" * 70)
    return "\n".join(lines)


def save_results(results_by_level: dict, output_dir: str = "results"):
    """Save results to JSON for later analysis."""
    os.makedirs(output_dir, exist_ok=True)

    # Convert numpy types to Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable = {}
    for level, agents in results_by_level.items():
        serializable[str(level)] = {}
        for agent_name, runs in agents.items():
            serializable[str(level)][agent_name] = [
                {k: convert(v) for k, v in run.items()}
                for run in runs
            ]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"results_{timestamp}.json")
    with open(filepath, 'w') as f:
        json.dump(serializable, f, indent=2)

    print(f"\nResults saved to: {filepath}")
    return filepath
