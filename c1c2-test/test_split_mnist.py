#!/usr/bin/env python3
"""
Split MNIST catastrophic forgetting test.

Task A: digits 0-4 (train 1000 steps)
Task B: digits 5-9 (train 1000 steps)

Uniform: standard Adam lr=0.001
delta-gated: Adam with per-example loss weighting by prediction error

MLP: 784 -> 64 -> 10, same init for both.
Measure Task A accuracy after Task B training.
"""

import argparse, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from torchvision import datasets, transforms


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def get_split_loaders(batch_size=64):
    tx = transforms.ToTensor()
    train = datasets.MNIST('data', train=True, download=True, transform=tx)
    test = datasets.MNIST('data', train=False, download=True, transform=tx)

    a_train_idx = [i for i, (_, y) in enumerate(train) if y < 5]
    b_train_idx = [i for i, (_, y) in enumerate(train) if y >= 5]
    a_test_idx = [i for i, (_, y) in enumerate(test) if y < 5]
    b_test_idx = [i for i, (_, y) in enumerate(test) if y >= 5]

    return {
        'a_train': DataLoader(Subset(train, a_train_idx), batch_size=batch_size, shuffle=True),
        'b_train': DataLoader(Subset(train, b_train_idx), batch_size=batch_size, shuffle=True),
        'a_test': DataLoader(Subset(test, a_test_idx), batch_size=512),
        'b_test': DataLoader(Subset(test, b_test_idx), batch_size=512),
    }


def compute_accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += len(y)
    model.train()
    return correct / total if total > 0 else 0.0


def to_onehot(y, n_classes=10):
    oh = torch.zeros(len(y), n_classes)
    oh.scatter_(1, y.unsqueeze(1), 1.0)
    return oh


def train_step_uniform(model, opt, x, y):
    logits = model(x)
    target = to_onehot(y)
    loss = F.mse_loss(logits, target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def train_step_gated(model, opt, x, y, threshold=0.02):
    logits = model(x)
    target = to_onehot(y)
    per_example_mse = torch.mean((logits - target) ** 2, dim=1)

    with torch.no_grad():
        # Hard gating: mastered (below threshold) get near-zero weight,
        # surprised (above threshold) get full weight.
        # Steep sigmoid (100x) approximates a hard step function.
        scale = torch.sigmoid(100.0 * (per_example_mse - threshold))

    weighted_loss = (per_example_mse * scale).mean()
    opt.zero_grad()
    weighted_loss.backward()
    opt.step()
    return weighted_loss.item()


def run_seed(seed, loaders, steps_a=1000, steps_b=1000, lr=0.001,
             threshold=0.5, eval_interval=50):

    torch.manual_seed(seed)
    model_u = MLP()
    torch.manual_seed(seed)
    model_g = MLP()

    opt_u = torch.optim.Adam(model_u.parameters(), lr=lr)
    opt_g = torch.optim.Adam(model_g.parameters(), lr=lr)

    eval_steps = []
    u_a_acc, u_b_acc = [], []
    g_a_acc, g_b_acc = [], []

    step = 0

    # Phase 1: Task A (digits 0-4)
    a_iter = iter(loaders['a_train'])
    for _ in range(steps_a):
        try:
            x, y = next(a_iter)
        except StopIteration:
            a_iter = iter(loaders['a_train'])
            x, y = next(a_iter)

        train_step_uniform(model_u, opt_u, x, y)
        train_step_gated(model_g, opt_g, x, y, threshold)
        step += 1

        if step % eval_interval == 0:
            eval_steps.append(step)
            u_a_acc.append(compute_accuracy(model_u, loaders['a_test']))
            u_b_acc.append(compute_accuracy(model_u, loaders['b_test']))
            g_a_acc.append(compute_accuracy(model_g, loaders['a_test']))
            g_b_acc.append(compute_accuracy(model_g, loaders['b_test']))

    # Phase 2: Task B (digits 5-9) with 10% replay from Task A
    # BOTH agents see the same mixed batches (fair comparison).
    # The difference: uniform trains on replayed Task A examples with full
    # gradient (causing interference). delta-gated sees low delta on mastered
    # Task A examples and downweights their gradient (protecting old weights).
    b_iter = iter(loaders['b_train'])
    a_replay_iter = iter(loaders['a_train'])
    for _ in range(steps_b):
        try:
            xb, yb = next(b_iter)
        except StopIteration:
            b_iter = iter(loaders['b_train'])
            xb, yb = next(b_iter)

        # Mix in ~10% Task A replay
        try:
            xa, ya = next(a_replay_iter)
        except StopIteration:
            a_replay_iter = iter(loaders['a_train'])
            xa, ya = next(a_replay_iter)

        n_replay = max(1, len(xb) // 5)  # ~20% replay to create gradient interference
        x = torch.cat([xb, xa[:n_replay]], dim=0)
        y = torch.cat([yb, ya[:n_replay]], dim=0)

        train_step_uniform(model_u, opt_u, x, y)
        train_step_gated(model_g, opt_g, x, y, threshold)
        step += 1

        if step % eval_interval == 0:
            eval_steps.append(step)
            u_a_acc.append(compute_accuracy(model_u, loaders['a_test']))
            u_b_acc.append(compute_accuracy(model_u, loaders['b_test']))
            g_a_acc.append(compute_accuracy(model_g, loaders['a_test']))
            g_b_acc.append(compute_accuracy(model_g, loaders['b_test']))

    return {
        'steps': np.array(eval_steps),
        'u_a': np.array(u_a_acc), 'u_b': np.array(u_b_acc),
        'g_a': np.array(g_a_acc), 'g_b': np.array(g_b_acc),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--steps-a', type=int, default=1000)
    parser.add_argument('--steps-b', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--threshold', type=float, default=0.02)
    parser.add_argument('--eval-interval', type=int, default=50)
    args = parser.parse_args()

    print("=" * 64)
    print("  Split MNIST: delta-Gated vs Uniform (Catastrophic Forgetting)")
    print("=" * 64)
    print(f"  Seeds: {args.seeds} | Task A steps: {args.steps_a} | Task B steps: {args.steps_b}")
    print(f"  LR: {args.lr} | delta threshold: {args.threshold}")
    print(f"  MLP: 784 -> 64 -> 10")
    print()

    loaders = get_split_loaders()

    all_results = []
    for seed in range(args.seeds):
        r = run_seed(seed, loaders, args.steps_a, args.steps_b,
                     args.lr, args.threshold, args.eval_interval)
        all_results.append(r)

        mid = args.steps_a // args.eval_interval - 1
        print(f"  Seed {seed:>2d}: "
              f"U taskA {r['u_a'][mid]:.0%}->{r['u_a'][-1]:.0%}  "
              f"G taskA {r['g_a'][mid]:.0%}->{r['g_a'][-1]:.0%}  "
              f"U taskB {r['u_b'][-1]:.0%}  G taskB {r['g_b'][-1]:.0%}")

    steps = all_results[0]['steps']
    u_a = np.array([r['u_a'] for r in all_results])
    u_b = np.array([r['u_b'] for r in all_results])
    g_a = np.array([r['g_a'] for r in all_results])
    g_b = np.array([r['g_b'] for r in all_results])

    mu_ua, su_ua = np.mean(u_a, 0), np.std(u_a, 0)
    mu_ub, su_ub = np.mean(u_b, 0), np.std(u_b, 0)
    mu_ga, su_ga = np.mean(g_a, 0), np.std(g_a, 0)
    mu_gb, su_gb = np.mean(g_b, 0), np.std(g_b, 0)

    mid = args.steps_a // args.eval_interval - 1

    print(f"\n{'='*64}")
    print(f"  RESULTS (mean over {args.seeds} seeds)")
    print(f"{'='*64}")
    print(f"  {'':>14}  {'After Task A':>13}  {'After Task B':>13}  {'Forgot':>8}")
    print(f"  {'-'*54}")
    u_forgot = mu_ua[mid] - mu_ua[-1]
    g_forgot = mu_ga[mid] - mu_ga[-1]
    print(f"  {'Uniform':>14}  {mu_ua[mid]:>13.1%}  {mu_ua[-1]:>13.1%}  {u_forgot:>8.1%}")
    print(f"  {'delta-gated':>14}  {mu_ga[mid]:>13.1%}  {mu_ga[-1]:>13.1%}  {g_forgot:>8.1%}")
    print()
    print(f"  Task B final:  Uniform={mu_ub[-1]:.1%}  delta-gated={mu_gb[-1]:.1%}")
    print()
    gap = g_forgot - u_forgot
    print(f"  Forgetting reduction (delta-gated vs uniform): {-gap:+.1%}")
    print(f"  Uniform forgot {u_forgot:.1%}, delta-gated forgot {g_forgot:.1%}")
    verdict = "PASS" if g_forgot < u_forgot - 0.02 else "FAIL"
    print(f"  [{verdict}] delta-gating reduces catastrophic forgetting")

    # Plot
    os.makedirs("results", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.plot(steps, mu_ua, 'b-', lw=2, label='Uniform')
    ax1.fill_between(steps, mu_ua-su_ua, np.minimum(mu_ua+su_ua, 1), alpha=.12, color='blue')
    ax1.plot(steps, mu_ga, 'r-', lw=2, label='delta-gated')
    ax1.fill_between(steps, mu_ga-su_ga, np.minimum(mu_ga+su_ga, 1), alpha=.12, color='red')
    ax1.axvline(x=args.steps_a, color='gray', ls='--', lw=1.5, label='Task B starts')
    ax1.set_xlabel('Steps'); ax1.set_ylabel('Accuracy')
    ax1.set_title('Task A Accuracy (digits 0-4)\n= Retention')
    ax1.legend(); ax1.set_ylim(-0.05, 1.05); ax1.grid(True, alpha=0.3)

    ax2.plot(steps, mu_ub, 'b-', lw=2, label='Uniform')
    ax2.fill_between(steps, mu_ub-su_ub, np.minimum(mu_ub+su_ub, 1), alpha=.12, color='blue')
    ax2.plot(steps, mu_gb, 'r-', lw=2, label='delta-gated')
    ax2.fill_between(steps, mu_gb-su_gb, np.minimum(mu_gb+su_gb, 1), alpha=.12, color='red')
    ax2.axvline(x=args.steps_a, color='gray', ls='--', lw=1.5, label='Task B starts')
    ax2.set_xlabel('Steps'); ax2.set_ylabel('Accuracy')
    ax2.set_title('Task B Accuracy (digits 5-9)\n= Adaptation')
    ax2.legend(); ax2.set_ylim(-0.05, 1.05); ax2.grid(True, alpha=0.3)

    fig.suptitle(f'Split MNIST: delta-Gated vs Uniform Backprop\n'
                 f'784->64->10 MLP, {args.seeds} seeds, '
                 f'threshold={args.threshold}', fontsize=13)
    fig.tight_layout()

    fp = "results/split_mnist_forgetting.png"
    fig.savefig(fp, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved: {fp}")
    plt.close()


if __name__ == '__main__':
    main()
