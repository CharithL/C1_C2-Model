#!/usr/bin/env python3
"""
Test: Does δ-gated learning converge faster than uniform backprop?

Setup:
  - 8 cells, 3 causal rules (0→3 green, 2→5 red, 4→7 yellow)
  - Two identical MLPs (same architecture, same init seed, same data order)
  - Agent A: uniform Adam lr=0.01 on every step
  - Agent B: δ-gated Adam, lr scaled by sigmoid(10*(δ-threshold)), skip when δ < threshold
  - Both see the same pre-generated action sequence (controls for exploration)

Measures prediction accuracy every 10 steps on all 8 actions.
Runs 50 seeds. Plots mean accuracy ± std for both agents.

Usage:
  python test_delta_gating.py --seeds 50
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Fix Windows console encoding for unicode
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ───────────────────────────────────────────────────────────────
# Tiny 8-cell environment with 3 fixed causal rules
# ───────────────────────────────────────────────────────────────

NUM_CELLS = 8
NUM_COLORS = 6
STATE_DIM = NUM_CELLS * (NUM_COLORS + 1)  # 56: 7 dims per cell (6 color one-hot + 1 state)

# Rules: source_cell → target_cell gets set to color
RULES = [
    (0, 3, 3),  # cell 0 → cell 3 turns green (color 3)
    (2, 5, 1),  # cell 2 → cell 5 turns red   (color 1)
    (4, 7, 4),  # cell 4 → cell 7 turns yellow (color 4)
]
RULE_SOURCES = {r[0] for r in RULES}


def make_observation(colors):
    """8 cells → 56-dim vector (6 color one-hot + 1 state bit per cell)."""
    obs = np.zeros(STATE_DIM, dtype=np.float32)
    for i in range(NUM_CELLS):
        base = i * 7
        obs[base + colors[i]] = 1.0
        # state bit stays 0 (we don't use it in this test)
    return obs


INITIAL_COLORS = np.zeros(NUM_CELLS, dtype=int)  # All cells start black (color 0)


def env_step(rng, action):
    """
    Fixed initial state (all black). Rules always produce the same delta
    for a given action, making the MLP's job a pure lookup mapping.
    Returns: (state_before, state_after, true_delta)
    """
    colors_before = INITIAL_COLORS.copy()
    state_before = make_observation(colors_before)

    colors_after = colors_before.copy()
    for src, tgt, color in RULES:
        if action == src:
            colors_after[tgt] = color
    state_after = make_observation(colors_after)

    true_delta = state_after - state_before
    return state_before, state_after, true_delta


def eval_accuracy(model, rng_eval, threshold=0.3):
    """
    Test model on all 8 actions. For each, generate a random grid,
    check if predicted delta matches true delta within threshold.
    Returns fraction correct (0..1).
    """
    correct = 0
    for action in range(NUM_CELLS):
        state_before, state_after, true_delta = env_step(rng_eval, action)

        state_t = torch.FloatTensor(state_before).unsqueeze(0)
        action_oh = torch.zeros(1, NUM_CELLS)
        action_oh[0, action] = 1.0

        with torch.no_grad():
            pred_delta = model(state_t, action_oh).numpy().flatten()

        # Correct if max absolute error per cell is within threshold
        if np.max(np.abs(pred_delta - true_delta)) < threshold:
            correct += 1

    return correct / NUM_CELLS


# ───────────────────────────────────────────────────────────────
# MLP world model (identical for both agents)
# ───────────────────────────────────────────────────────────────

class WorldModel(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=NUM_CELLS, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, state_dim),
        )

    def forward(self, state, action_oh):
        return self.net(torch.cat([state, action_oh], dim=-1))


# ───────────────────────────────────────────────────────────────
# Training loop for one seed
# ───────────────────────────────────────────────────────────────

def run_seed(seed, num_steps=500, eval_interval=10,
             base_lr=0.01, delta_threshold=0.01):
    """
    Train both agents on the same action sequence, same init weights.
    Returns two accuracy curves: (uniform_accs, gated_accs).
    """
    # Same random action sequence for both agents
    action_rng = np.random.RandomState(seed)
    action_sequence = action_rng.randint(0, NUM_CELLS, num_steps)

    # Same weight initialization
    torch.manual_seed(seed)
    model_uniform = WorldModel()
    torch.manual_seed(seed)
    model_gated = WorldModel()

    opt_uniform = torch.optim.Adam(model_uniform.parameters(), lr=base_lr)
    opt_gated = torch.optim.Adam(model_gated.parameters(), lr=base_lr)

    loss_fn = nn.MSELoss()

    # Separate RNGs for environment randomization (same for both)
    env_rng_uniform = np.random.RandomState(seed + 10000)
    env_rng_gated = np.random.RandomState(seed + 10000)  # Same seed = same grids

    uniform_accs = []
    gated_accs = []
    eval_steps = []

    gated_skipped = 0
    gated_trained = 0

    for step_idx in range(num_steps):
        action = action_sequence[step_idx]

        # ── Uniform agent: train on every example ──
        sb_u, sa_u, td_u = env_step(env_rng_uniform, action)
        state_t = torch.FloatTensor(sb_u).unsqueeze(0)
        target_t = torch.FloatTensor(td_u).unsqueeze(0)
        action_oh = torch.zeros(1, NUM_CELLS)
        action_oh[0, action] = 1.0

        pred_u = model_uniform(state_t, action_oh)
        loss_u = loss_fn(pred_u, target_t)
        opt_uniform.zero_grad()
        loss_u.backward()
        opt_uniform.step()

        # ── δ-gated agent: weight loss by surprise, skip if mastered ──
        sb_g, sa_g, td_g = env_step(env_rng_gated, action)
        state_t_g = torch.FloatTensor(sb_g).unsqueeze(0)
        target_t_g = torch.FloatTensor(td_g).unsqueeze(0)
        action_oh_g = torch.zeros(1, NUM_CELLS)
        action_oh_g[0, action] = 1.0

        with torch.no_grad():
            pred_check = model_gated(state_t_g, action_oh_g)
            delta = torch.mean((pred_check - target_t_g) ** 2).item()

        # Continuous δ-weighting: scale ∈ [0.01, 1.0] based on surprise
        # Low δ (mastered) → scale ≈ 0.01 (tiny gradient, keeps Adam fresh)
        # High δ (surprised) → scale ≈ 1.0 (full gradient)
        scale = torch.sigmoid(torch.tensor(10.0 * (delta - delta_threshold)))
        scale = 0.01 + 0.99 * scale  # Floor at 0.01, never fully skip

        pred_g = model_gated(state_t_g, action_oh_g)
        loss_g = loss_fn(pred_g, target_t_g) * scale
        opt_gated.zero_grad()
        loss_g.backward()
        opt_gated.step()

        if delta < delta_threshold:
            gated_skipped += 1  # "soft-skipped" (tiny gradient)
        else:
            gated_trained += 1  # Meaningful gradient

        # ── Evaluate every eval_interval steps ──
        if (step_idx + 1) % eval_interval == 0:
            eval_rng_u = np.random.RandomState(seed + 99999)
            eval_rng_g = np.random.RandomState(seed + 99999)
            acc_u = eval_accuracy(model_uniform, eval_rng_u)
            acc_g = eval_accuracy(model_gated, eval_rng_g)
            uniform_accs.append(acc_u)
            gated_accs.append(acc_g)
            eval_steps.append(step_idx + 1)

    return (np.array(eval_steps), np.array(uniform_accs), np.array(gated_accs),
            gated_skipped, gated_trained)


# ───────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="δ-gating convergence test")
    parser.add_argument('--seeds', type=int, default=50)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--eval-interval', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--threshold', type=float, default=0.01)
    args = parser.parse_args()

    print("=" * 60)
    print("  δ-Gated Learning vs Uniform Backprop")
    print("=" * 60)
    print(f"  Seeds: {args.seeds} | Steps: {args.steps} | LR: {args.lr}")
    print(f"  δ threshold: {args.threshold} | Eval interval: {args.eval_interval}")
    print(f"  Environment: {NUM_CELLS} cells, {len(RULES)} rules")
    print(f"  Rules: {RULES}")
    print()

    all_uniform = []
    all_gated = []
    all_skipped = []
    all_trained = []
    steps = None

    for seed in range(args.seeds):
        s, u, g, skipped, trained = run_seed(
            seed, args.steps, args.eval_interval, args.lr, args.threshold
        )
        all_uniform.append(u)
        all_gated.append(g)
        all_skipped.append(skipped)
        all_trained.append(trained)
        steps = s

        if seed < 3 or seed == args.seeds - 1:
            print(f"  Seed {seed:>3d}: uniform final={u[-1]:.0%}, "
                  f"gated final={g[-1]:.0%}, "
                  f"gated skipped={skipped}/{args.steps} ({skipped/args.steps:.0%})")

    all_uniform = np.array(all_uniform)  # (seeds, eval_points)
    all_gated = np.array(all_gated)

    mean_u = np.mean(all_uniform, axis=0)
    std_u = np.std(all_uniform, axis=0)
    mean_g = np.mean(all_gated, axis=0)
    std_g = np.std(all_gated, axis=0)

    # Find step where each agent first reaches 90% mean accuracy
    target = 0.90
    step_u90 = None
    step_g90 = None
    for i, s in enumerate(steps):
        if step_u90 is None and mean_u[i] >= target:
            step_u90 = s
        if step_g90 is None and mean_g[i] >= target:
            step_g90 = s

    print(f"\n{'='*60}")
    print(f"  RESULTS (mean over {args.seeds} seeds)")
    print(f"{'='*60}")
    print(f"  Uniform final accuracy:  {mean_u[-1]:.1%} ± {std_u[-1]:.1%}")
    print(f"  δ-Gated final accuracy:  {mean_g[-1]:.1%} ± {std_g[-1]:.1%}")
    print(f"  Uniform reaches 90% at:  step {step_u90 if step_u90 else 'NEVER'}")
    print(f"  δ-Gated reaches 90% at:  step {step_g90 if step_g90 else 'NEVER'}")
    if step_u90 and step_g90:
        speedup = step_u90 / step_g90
        print(f"  Speedup: {speedup:.1f}x faster")
    print(f"  δ-Gated skipped: {np.mean(all_skipped):.0f}/{args.steps} "
          f"({np.mean(all_skipped)/args.steps:.0%}) of updates")
    print(f"  δ-Gated trained: {np.mean(all_trained):.0f}/{args.steps} "
          f"({np.mean(all_trained)/args.steps:.0%}) of updates")

    # ── Plot ──
    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    ax.plot(steps, mean_u, 'b-', linewidth=2, label='Uniform backprop')
    ax.fill_between(steps, mean_u - std_u, mean_u + std_u, alpha=0.15, color='blue')

    ax.plot(steps, mean_g, 'r-', linewidth=2, label='δ-gated learning')
    ax.fill_between(steps, mean_g - std_g, mean_g + std_g, alpha=0.15, color='red')

    ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5, label='90% target')

    if step_u90:
        ax.axvline(x=step_u90, color='blue', linestyle=':', alpha=0.5)
        ax.annotate(f'Uniform: {step_u90}', xy=(step_u90, 0.9),
                    xytext=(step_u90 + 20, 0.82), fontsize=9, color='blue')
    if step_g90:
        ax.axvline(x=step_g90, color='red', linestyle=':', alpha=0.5)
        ax.annotate(f'δ-gated: {step_g90}', xy=(step_g90, 0.9),
                    xytext=(step_g90 + 20, 0.95), fontsize=9, color='red')

    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Prediction Accuracy (all 8 actions)', fontsize=12)
    ax.set_title(f'δ-Gated Learning vs Uniform Backprop\n'
                 f'8 cells, 3 rules, {args.seeds} seeds, lr={args.lr}', fontsize=13)
    ax.legend(fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    filepath = "results/delta_gating_convergence.png"
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved: {filepath}")
    plt.close()


if __name__ == '__main__':
    main()
