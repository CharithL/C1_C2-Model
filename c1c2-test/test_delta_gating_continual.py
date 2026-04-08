#!/usr/bin/env python3
"""
Continual learning: delta-gated vs uniform backprop under capacity pressure.

Key idea: a TINY network (hidden=16) must encode MANY rules (20).
When 8 rules swap at step 500, the uniform agent must repurpose weights
that encoded old rules -> catastrophic forgetting.
The delta-gated agent protects old-rule weights (delta~0 -> near-zero gradient)
and concentrates gradient on the 8 new rules.

Usage:
  python test_delta_gating_continual.py --cells 64 --rules 20 --swap 8 --hidden 16 --seeds 50
"""

import argparse, os, sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def make_observation(colors, num_cells, num_colors=6):
    obs = np.zeros(num_cells * 7, dtype=np.float32)
    for i in range(num_cells):
        obs[i * 7 + colors[i]] = 1.0
    return obs


def env_step(action, rules, num_cells, num_colors=6):
    colors_before = np.zeros(num_cells, dtype=int)
    state_before = make_observation(colors_before, num_cells)
    colors_after = colors_before.copy()
    for src, tgt, color in rules:
        if action == src:
            colors_after[tgt] = color
    state_after = make_observation(colors_after, num_cells)
    return state_before, state_after, state_after - state_before


def generate_rules(rng, num_cells, num_rules, num_colors=6):
    used_src = set()
    rules = []
    for _ in range(num_rules):
        for _attempt in range(1000):
            src = rng.randint(0, num_cells)
            tgt = rng.randint(0, num_cells)
            if src != tgt and src not in used_src:
                break
        color = rng.randint(1, num_colors)
        rules.append((src, tgt, color))
        used_src.add(src)
    return rules


def swap_rules(rules, rng, num_swap, num_cells, num_colors=6):
    indices = list(range(len(rules)))
    swap_idx = sorted(rng.choice(indices, size=num_swap, replace=False))
    keep_idx = [i for i in indices if i not in swap_idx]
    used_src = {rules[i][0] for i in keep_idx}
    new_rules = list(rules)
    for i in swap_idx:
        for _attempt in range(1000):
            src = rng.randint(0, num_cells)
            tgt = rng.randint(0, num_cells)
            if src != tgt and src not in used_src:
                break
        color = rng.randint(1, num_colors)
        new_rules[i] = (src, tgt, color)
        used_src.add(src)
    return new_rules, keep_idx, list(swap_idx)


def eval_rules(model, rules, rule_indices, num_cells, threshold=0.3):
    correct = 0
    for idx in rule_indices:
        src, tgt, color = rules[idx]
        sb, sa, td = env_step(src, rules, num_cells)
        state_t = torch.FloatTensor(sb).unsqueeze(0)
        action_oh = torch.zeros(1, num_cells)
        action_oh[0, src] = 1.0
        with torch.no_grad():
            pred = model(state_t, action_oh).numpy().flatten()
        if np.max(np.abs(pred - td)) < threshold:
            correct += 1
    return correct / max(1, len(rule_indices))


class WorldModel(nn.Module):
    def __init__(self, state_dim, action_dim, hidden):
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


def run_seed(seed, num_cells, num_rules, num_swap, hidden,
             phase1_steps, phase2_steps, eval_interval,
             base_lr, delta_threshold):

    state_dim = num_cells * 7
    total_steps = phase1_steps + phase2_steps

    rng = np.random.RandomState(seed)
    rules_p1 = generate_rules(rng, num_cells, num_rules)
    rules_p2, kept_idx, swapped_idx = swap_rules(rules_p1, rng, num_swap, num_cells)

    action_rng = np.random.RandomState(seed + 5000)
    action_seq = action_rng.randint(0, num_cells, total_steps)

    torch.manual_seed(seed)
    model_u = WorldModel(state_dim, num_cells, hidden)
    torch.manual_seed(seed)
    model_g = WorldModel(state_dim, num_cells, hidden)

    opt_u = torch.optim.Adam(model_u.parameters(), lr=base_lr)
    opt_g = torch.optim.Adam(model_g.parameters(), lr=base_lr)
    loss_fn = nn.MSELoss()

    eval_steps = []
    u_retain, u_adapt, g_retain, g_adapt = [], [], [], []

    for step in range(total_steps):
        action = action_seq[step]
        active = rules_p1 if step < phase1_steps else rules_p2

        sb, sa, td = env_step(action, active, num_cells)
        st = torch.FloatTensor(sb).unsqueeze(0)
        tt = torch.FloatTensor(td).unsqueeze(0)
        ah = torch.zeros(1, num_cells); ah[0, action] = 1.0

        # Uniform
        pred_u = model_u(st, ah)
        loss_u = loss_fn(pred_u, tt)
        opt_u.zero_grad(); loss_u.backward(); opt_u.step()

        # delta-gated
        with torch.no_grad():
            pc = model_g(st, ah)
            delta = torch.mean((pc - tt) ** 2).item()
        scale = torch.sigmoid(torch.tensor(10.0 * (delta - delta_threshold)))
        scale = 0.01 + 0.99 * scale
        pred_g = model_g(st, ah)
        loss_g = loss_fn(pred_g, tt) * scale
        opt_g.zero_grad(); loss_g.backward(); opt_g.step()

        if (step + 1) % eval_interval == 0:
            eval_steps.append(step + 1)
            er = rules_p1 if step < phase1_steps else rules_p2
            u_retain.append(eval_rules(model_u, er, kept_idx, num_cells))
            u_adapt.append(eval_rules(model_u, er, swapped_idx, num_cells))
            g_retain.append(eval_rules(model_g, er, kept_idx, num_cells))
            g_adapt.append(eval_rules(model_g, er, swapped_idx, num_cells))

    return {
        'steps': np.array(eval_steps),
        'u_retain': np.array(u_retain), 'u_adapt': np.array(u_adapt),
        'g_retain': np.array(g_retain), 'g_adapt': np.array(g_adapt),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells', type=int, default=64)
    parser.add_argument('--rules', type=int, default=20)
    parser.add_argument('--swap', type=int, default=8)
    parser.add_argument('--hidden', type=int, default=16)
    parser.add_argument('--seeds', type=int, default=50)
    parser.add_argument('--phase1', type=int, default=2000)
    parser.add_argument('--phase2', type=int, default=2000)
    parser.add_argument('--eval-interval', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--threshold', type=float, default=0.01)
    args = parser.parse_args()

    total = args.phase1 + args.phase2
    state_dim = args.cells * 7
    n_params = ((state_dim + args.cells) * args.hidden + args.hidden
                + args.hidden * args.hidden + args.hidden
                + args.hidden * state_dim + state_dim)

    print("=" * 64)
    print("  Continual Learning: delta-Gated vs Uniform (capacity pressure)")
    print("=" * 64)
    print(f"  Cells: {args.cells} | Rules: {args.rules} | Swap: {args.swap}")
    print(f"  Hidden: {args.hidden} | Params: ~{n_params:,}")
    print(f"  Phase1: {args.phase1} | Phase2: {args.phase2} | Seeds: {args.seeds}")
    print(f"  Capacity ratio: {args.rules} rules / {args.hidden} hidden = "
          f"{args.rules/args.hidden:.1f}x pressure")
    print()

    all_results = []
    for seed in range(args.seeds):
        r = run_seed(seed, args.cells, args.rules, args.swap, args.hidden,
                     args.phase1, args.phase2, args.eval_interval,
                     args.lr, args.threshold)
        all_results.append(r)

        if seed < 3 or seed == args.seeds - 1:
            print(f"  Seed {seed:>3d}: "
                  f"U ret={r['u_retain'][-1]:.0%} adp={r['u_adapt'][-1]:.0%} | "
                  f"G ret={r['g_retain'][-1]:.0%} adp={r['g_adapt'][-1]:.0%}")

    steps = all_results[0]['steps']
    u_ret = np.array([r['u_retain'] for r in all_results])
    u_adp = np.array([r['u_adapt'] for r in all_results])
    g_ret = np.array([r['g_retain'] for r in all_results])
    g_adp = np.array([r['g_adapt'] for r in all_results])

    mu_ur, su_ur = np.mean(u_ret, 0), np.std(u_ret, 0)
    mu_ua, su_ua = np.mean(u_adp, 0), np.std(u_adp, 0)
    mu_gr, su_gr = np.mean(g_ret, 0), np.std(g_ret, 0)
    mu_ga, su_ga = np.mean(g_adp, 0), np.std(g_adp, 0)

    ur_f, ua_f = mu_ur[-1], mu_ua[-1]
    gr_f, ga_f = mu_gr[-1], mu_ga[-1]

    print(f"\n{'='*64}")
    print(f"  RESULTS @ step {total} (mean over {args.seeds} seeds)")
    print(f"{'='*64}")
    print(f"  {'':>12}  {'Retention':>10}  {'Adaptation':>11}  {'Combined':>10}")
    print(f"  {'-'*48}")
    print(f"  {'Uniform':>12}  {ur_f:>10.0%}  {ua_f:>11.0%}  {(ur_f+ua_f)/2:>10.0%}")
    print(f"  {'delta-gated':>12}  {gr_f:>10.0%}  {ga_f:>11.0%}  {(gr_f+ga_f)/2:>10.0%}")
    print()
    gap_r = gr_f - ur_f
    gap_a = ga_f - ua_f
    print(f"  Retention advantage (gated - uniform): {gap_r:+.0%}")
    print(f"  Adaptation advantage (gated - uniform): {gap_a:+.0%}")
    verdict = "PASS" if gap_r > 0.05 else "FAIL"
    print(f"  [{verdict}] delta-gating protects old rules (retention gap > 5pp)")

    # Plot
    os.makedirs("results", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    n_kept = args.rules - args.swap

    ax1.plot(steps, mu_ur, 'b-', lw=2, label='Uniform')
    ax1.fill_between(steps, np.maximum(mu_ur-su_ur,0), np.minimum(mu_ur+su_ur,1), alpha=.12, color='blue')
    ax1.plot(steps, mu_gr, 'r-', lw=2, label='delta-gated')
    ax1.fill_between(steps, np.maximum(mu_gr-su_gr,0), np.minimum(mu_gr+su_gr,1), alpha=.12, color='red')
    ax1.axvline(x=args.phase1, color='gray', ls='--', lw=1.5, label='Rules swap')
    ax1.set_xlabel('Steps'); ax1.set_ylabel('Accuracy')
    ax1.set_title(f'Retention ({n_kept} unchanged rules)')
    ax1.legend(); ax1.set_ylim(-0.05, 1.05); ax1.grid(True, alpha=0.3)

    ax2.plot(steps, mu_ua, 'b-', lw=2, label='Uniform')
    ax2.fill_between(steps, np.maximum(mu_ua-su_ua,0), np.minimum(mu_ua+su_ua,1), alpha=.12, color='blue')
    ax2.plot(steps, mu_ga, 'r-', lw=2, label='delta-gated')
    ax2.fill_between(steps, np.maximum(mu_ga-su_ga,0), np.minimum(mu_ga+su_ga,1), alpha=.12, color='red')
    ax2.axvline(x=args.phase1, color='gray', ls='--', lw=1.5, label='Rules swap')
    ax2.set_xlabel('Steps'); ax2.set_ylabel('Accuracy')
    ax2.set_title(f'Adaptation ({args.swap} new rules)')
    ax2.legend(); ax2.set_ylim(-0.05, 1.05); ax2.grid(True, alpha=0.3)

    fig.suptitle(f'Continual Learning Under Capacity Pressure\n'
                 f'{args.cells} cells, {args.rules} rules, {args.swap} swapped, '
                 f'hidden={args.hidden}, {args.seeds} seeds', fontsize=13)
    fig.tight_layout()

    filepath = "results/delta_gating_continual.png"
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved: {filepath}")
    plt.close()


if __name__ == '__main__':
    main()
