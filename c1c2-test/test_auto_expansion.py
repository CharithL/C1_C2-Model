#!/usr/bin/env python3
"""
Test: Can Ljung-Box autocorrelation detection automatically trigger C1 expansion?

This is the genuinely novel claim: no published system uses statistical tests
on prediction errors as online triggers for representational expansion.

Setup: Level 2 (order matters). Cell A then cell B -> target changes.
A alone, B alone, B then A -> nothing.

Three table-based agents:
  1. Fixed single-cell table (baseline) -- cannot represent sequences
  2. Fixed sequence table (oracle) -- has sequential memory from start
  3. Auto-expanding table (C1/C2) -- starts single-cell, expands when
     Ljung-Box or Kruskal detects structured errors

50 seeds. 400 steps each.

Usage:
  python test_auto_expansion.py --seeds 50 --steps 400
"""

import argparse, os, sys
import numpy as np
from collections import defaultdict
from scipy.stats import kruskal as scipy_kruskal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

try:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("WARNING: statsmodels not installed. pip install statsmodels")

# ---------------------------------------------------------------
# Environment: 64 cells, 1 ordered rule, single-cell actions
# ---------------------------------------------------------------

NUM_CELLS = 8
NUM_COLORS = 6


def generate_ordered_rule(rng):
    """Pick random A, B, target, color for an ordered rule."""
    cells = rng.choice(NUM_CELLS, size=3, replace=False)
    a, b, target = int(cells[0]), int(cells[1]), int(cells[2])
    color = rng.randint(1, NUM_COLORS)
    return a, b, target, color


class Env:
    def __init__(self, a, b, target, color):
        self.a = a
        self.b = b
        self.target = target
        self.color = color
        self.prev_action = None

    def step(self, action):
        """Returns list of changed cell indices (by color change from black)."""
        changed = []
        # Rule fires only if prev_action == A and action == B
        if self.prev_action == self.a and action == self.b:
            changed.append(self.target)
        self.prev_action = action
        return changed


# ---------------------------------------------------------------
# Agent 1: Fixed single-cell table (no sequence memory)
# ---------------------------------------------------------------

class FixedSingleAgent:
    def __init__(self):
        self.table = defaultdict(list)  # cell -> [frozenset, ...]

    def record(self, cell, changed):
        self.table[cell].append(frozenset(changed))

    def predict(self, cell, target):
        """Does activating cell cause target to change?"""
        obs = self.table.get(cell, [])
        if not obs:
            return False
        freq = sum(1 for o in obs if target in o) / len(obs)
        return freq > 0.5

    def predict_seq(self, prev_cell, cell, target):
        """No sequence memory -- fall back to single."""
        return self.predict(cell, target)


# ---------------------------------------------------------------
# Agent 2: Fixed sequence table (oracle -- has both from start)
# ---------------------------------------------------------------

class FixedSequenceAgent:
    def __init__(self):
        self.single = defaultdict(list)
        self.sequence = defaultdict(list)
        self.prev_cell = None

    def record(self, cell, changed):
        self.single[cell].append(frozenset(changed))
        if self.prev_cell is not None:
            self.sequence[(self.prev_cell, cell)].append(frozenset(changed))
        self.prev_cell = cell

    def predict(self, cell, target):
        obs = self.single.get(cell, [])
        if not obs:
            return False
        return sum(1 for o in obs if target in o) / len(obs) > 0.5

    def predict_seq(self, prev_cell, cell, target):
        obs = self.sequence.get((prev_cell, cell), [])
        if len(obs) >= 2:
            freq = sum(1 for o in obs if target in o) / len(obs)
            if freq > 0.5:
                return True
        return self.predict(cell, target)


# ---------------------------------------------------------------
# Agent 3: Auto-expanding table (the C1/C2 agent)
# ---------------------------------------------------------------

class AutoExpandAgent:
    def __init__(self, analysis_interval=50):
        self.single = defaultdict(list)
        self.sequence = defaultdict(list)
        self.prev_cell = None
        self.has_sequence_memory = False  # Starts WITHOUT sequence memory

        # Error tracking for Ljung-Box / Kruskal
        self.error_history = []       # 1 = surprise, 0 = correct
        self.prev_action_history = [] # What was prev_cell when error occurred
        self.analysis_interval = analysis_interval
        self.step_count = 0

        # Expansion log
        self.expanded = False
        self.expansion_step = None
        self.expansion_lb_p = None
        self.expansion_kr_p = None

    def record(self, cell, changed):
        self.single[cell].append(frozenset(changed))
        if self.has_sequence_memory and self.prev_cell is not None:
            self.sequence[(self.prev_cell, cell)].append(frozenset(changed))
        self.prev_cell = cell

    def predict(self, cell, target):
        obs = self.single.get(cell, [])
        if not obs:
            return False
        return sum(1 for o in obs if target in o) / len(obs) > 0.5

    def predict_seq(self, prev_cell, cell, target):
        if self.has_sequence_memory:
            obs = self.sequence.get((prev_cell, cell), [])
            if len(obs) >= 2:
                freq = sum(1 for o in obs if target in o) / len(obs)
                if freq > 0.5:
                    return True
        return self.predict(cell, target)

    def observe_error(self, was_wrong, prev_action):
        """Record whether prediction was wrong and what prev_action was."""
        self.error_history.append(1 if was_wrong else 0)
        self.prev_action_history.append(prev_action)
        self.step_count += 1

        # Run analysis every N steps
        if (self.step_count % self.analysis_interval == 0
                and len(self.error_history) >= self.analysis_interval
                and not self.expanded):
            self._analyze_and_maybe_expand()

    def _analyze_and_maybe_expand(self):
        errors = np.array(self.error_history[-self.analysis_interval:])
        prev_actions = self.prev_action_history[-self.analysis_interval:]

        # Need some variance in errors to test
        if np.std(errors) < 0.01:
            return

        # Test 1: Ljung-Box autocorrelation
        lb_p = 1.0
        if HAS_STATSMODELS and len(errors) >= 20:
            try:
                lb_result = acorr_ljungbox(errors, lags=[1, 2, 3], return_df=True)
                lb_p = float(lb_result['lb_pvalue'].min())
            except Exception:
                lb_p = 1.0

        # Test 2: Kruskal-Wallis -- do errors cluster by previous action?
        groups = defaultdict(list)
        for i, (err, prev) in enumerate(zip(errors, prev_actions)):
            if prev is not None:
                groups[prev].append(err)

        kr_p = 1.0
        valid_groups = [g for g in groups.values() if len(g) >= 3]
        if len(valid_groups) >= 2:
            # Need variance in at least one group
            has_variance = any(np.std(g) > 0 for g in valid_groups)
            if has_variance:
                try:
                    kr_p = float(scipy_kruskal(*valid_groups).pvalue)
                except Exception:
                    kr_p = 1.0

        # Decision: either test fires -> expand
        if lb_p < 0.05 or kr_p < 0.05:
            self.has_sequence_memory = True
            self.expanded = True
            self.expansion_step = self.step_count
            self.expansion_lb_p = lb_p
            self.expansion_kr_p = kr_p


# ---------------------------------------------------------------
# Training + Evaluation
# ---------------------------------------------------------------

def run_seed(seed, num_steps=400, analysis_interval=50):
    rng = np.random.RandomState(seed)
    a, b, target, color = generate_ordered_rule(rng)

    env1 = Env(a, b, target, color)
    env2 = Env(a, b, target, color)
    env3 = Env(a, b, target, color)

    agent1 = FixedSingleAgent()
    agent2 = FixedSequenceAgent()
    agent3 = AutoExpandAgent(analysis_interval=analysis_interval)

    # Uniform random with 8 cells — each pair occurs ~400/64 = 6 times
    action_rng = np.random.RandomState(seed + 1000)
    action_seq = action_rng.randint(0, NUM_CELLS, num_steps)

    for step in range(num_steps):
        action = int(action_seq[step])

        ch1 = env1.step(action)
        ch2 = env2.step(action)
        ch3 = env3.step(action)

        agent1.record(action, ch1)
        agent2.record(action, ch2)
        agent3.record(action, ch3)

        # Agent 3: check if prediction was wrong
        # "Did I predict an effect for this action?"
        predicted = agent3.predict(action, target)
        actual = target in ch3
        was_wrong = (predicted != actual)
        prev = env3.prev_action  # This is now `action` after env3.step
        # We want the prev action BEFORE this step
        # env stores prev_action as `action` after step, so the prev
        # before this step is the second-to-last action
        prev_before = action_seq[step - 1] if step > 0 else None
        agent3.observe_error(was_wrong, prev_before)

    # Evaluate: confusion tests
    # Positive: does A-then-B cause target to change? (yes)
    # Negative: does B-then-A cause target to change? (no)
    results = {}
    for name, agent in [('single', agent1), ('oracle', agent2), ('auto', agent3)]:
        pos = agent.predict_seq(a, b, target)   # A then B -> should be True
        neg = agent.predict_seq(b, a, target)    # B then A -> should be False
        pos_correct = pos == True
        neg_correct = neg == False
        causal = pos_correct and neg_correct
        results[name] = {
            'pos': pos_correct,
            'neg': neg_correct,
            'causal': causal,
        }

    results['auto']['expanded'] = agent3.expanded
    results['auto']['expansion_step'] = agent3.expansion_step
    results['auto']['expansion_lb_p'] = agent3.expansion_lb_p
    results['auto']['expansion_kr_p'] = agent3.expansion_kr_p
    results['rule'] = (a, b, target, color)

    return results


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=50)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--analysis-interval', type=int, default=50)
    args = parser.parse_args()

    print("=" * 70)
    print("  Auto C1 Expansion via Ljung-Box Error Structure Detection")
    print("=" * 70)
    print(f"  Seeds: {args.seeds} | Steps: {args.steps} | Analysis every {args.analysis_interval}")
    print(f"  {NUM_CELLS} cells, 1 ordered rule per seed (A then B -> target changes)")
    print(f"  statsmodels available: {HAS_STATSMODELS}")
    print()

    all_results = []
    for seed in range(args.seeds):
        r = run_seed(seed, args.steps, args.analysis_interval)
        all_results.append(r)

        if seed < 5 or seed == args.seeds - 1:
            a, b, t, c = r['rule']
            exp = r['auto']
            exp_str = (f"EXPANDED step {exp['expansion_step']} "
                       f"(LB={exp['expansion_lb_p']:.4f} KR={exp['expansion_kr_p']:.4f})"
                       if exp['expanded'] else "no expansion")
            print(f"  Seed {seed:>2d}: rule=({a}->{b}->T{t}) "
                  f"single={r['single']['causal']:.0f} "
                  f"oracle={r['oracle']['causal']:.0f} "
                  f"auto={r['auto']['causal']:.0f} | {exp_str}")

    # Aggregate
    single_causal = [r['single']['causal'] for r in all_results]
    oracle_causal = [r['oracle']['causal'] for r in all_results]
    auto_causal = [r['auto']['causal'] for r in all_results]
    expanded = [r['auto']['expanded'] for r in all_results]
    expansion_steps = [r['auto']['expansion_step'] for r in all_results if r['auto']['expanded']]
    expansion_lb = [r['auto']['expansion_lb_p'] for r in all_results if r['auto']['expanded']]

    n_expanded = sum(expanded)

    print(f"\n{'='*70}")
    print(f"  RESULTS (n={args.seeds})")
    print(f"{'='*70}")
    print(f"  {'Agent':<25} {'Causal Acc':>11} {'Pos Acc':>9} {'Neg Acc':>9}")
    print(f"  {'-'*56}")

    #
    for label, key in [('Fixed single (baseline)', 'single'),
                       ('Fixed sequence (oracle)', 'oracle'),
                       ('Auto-expanding (C1/C2)', 'auto')]:
        pos = np.mean([r[key]['pos'] for r in all_results])
        neg = np.mean([r[key]['neg'] for r in all_results])
        cau = np.mean([r[key]['causal'] for r in all_results])
        print(f"  {label:<25} {cau:>11.0%} {pos:>9.0%} {neg:>9.0%}")

    print()
    print(f"  C1 Expansion triggered: {n_expanded}/{args.seeds} seeds ({n_expanded/args.seeds:.0%})")
    if expansion_steps:
        print(f"  Mean expansion step: {np.mean(expansion_steps):.0f} "
              f"(+/- {np.std(expansion_steps):.0f})")
        print(f"  Mean Ljung-Box p at trigger: {np.mean(expansion_lb):.4f}")

    # Auto-expanding accuracy split by whether expansion triggered
    if n_expanded > 0 and n_expanded < args.seeds:
        exp_causal = np.mean([r['auto']['causal'] for r in all_results if r['auto']['expanded']])
        noexp_causal = np.mean([r['auto']['causal'] for r in all_results if not r['auto']['expanded']])
        print(f"\n  Auto agent when expanded: {exp_causal:.0%} causal")
        print(f"  Auto agent when NOT expanded: {noexp_causal:.0%} causal")
    elif n_expanded == args.seeds:
        print(f"\n  All seeds expanded! Auto agent causal: {np.mean(auto_causal):.0%}")

    verdict = "PASS" if n_expanded / args.seeds > 0.80 else "FAIL"
    print(f"\n  [{verdict}] Expansion triggers in >{80}% of seeds")

    # Plot
    os.makedirs("results", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: causal accuracy comparison
    agents = ['Fixed Single', 'Fixed Sequence\n(oracle)', 'Auto-Expanding\n(C1/C2)']
    accs = [np.mean(single_causal), np.mean(oracle_causal), np.mean(auto_causal)]
    stds = [np.std(single_causal), np.std(oracle_causal), np.std(auto_causal)]
    colors = ['#4477AA', '#66CCEE', '#EE6677']
    bars = ax1.bar(agents, accs, yerr=stds, color=colors, capsize=5, edgecolor='black', lw=0.8)
    ax1.set_ylabel('Causal Accuracy', fontsize=12)
    ax1.set_title('Causal Accuracy by Agent Type', fontsize=13)
    ax1.set_ylim(0, 1.1)
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                 f'{acc:.0%}', ha='center', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    # Right: expansion timing histogram
    if expansion_steps:
        ax2.hist(expansion_steps, bins=range(0, args.steps + 50, 50),
                 color='#EE6677', edgecolor='black', alpha=0.8)
        ax2.set_xlabel('Step at which C1 expansion triggered', fontsize=12)
        ax2.set_ylabel('Number of seeds', fontsize=12)
        ax2.set_title(f'C1 Expansion Timing\n({n_expanded}/{args.seeds} seeds triggered)',
                      fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')
    else:
        ax2.text(0.5, 0.5, 'No expansions triggered', ha='center', va='center',
                 fontsize=14, transform=ax2.transAxes)
        ax2.set_title('C1 Expansion Timing', fontsize=13)

    fig.suptitle(f'Auto C1 Expansion via Error Structure Detection\n'
                 f'{NUM_CELLS} cells, ordered rule, {args.seeds} seeds, {args.steps} steps',
                 fontsize=14)
    fig.tight_layout()

    fp = "results/auto_expansion.png"
    fig.savefig(fp, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved: {fp}")
    plt.close()


if __name__ == '__main__':
    main()
