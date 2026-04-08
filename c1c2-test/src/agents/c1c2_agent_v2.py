"""
C1/C2 Agent V2 — Table with sequential memory + hypothesis-discriminating curiosity.

The table stores BOTH single-cell AND two-step-sequence entries:
  single[cell] -> list of observed effects
  sequence[(prev, cell)] -> list of observed effects

This is the C1 expansion: adding a temporal/sequential primitive to the
representational vocabulary so levels 2, 4, 5 can be discovered.
"""

import numpy as np
from collections import defaultdict


class TableWorldModel:
    """
    Stores both single-cell and (prev, curr) sequence observations.
    Predictions check sequence first (more specific), fallback to single.
    """

    def __init__(self):
        self.single = defaultdict(list)    # cell -> [frozenset(changed), ...]
        self.sequence = defaultdict(list)  # (prev, cell) -> [frozenset(changed), ...]
        self.prev_cell = None

    def record(self, cell, changed_cells):
        cs = frozenset(changed_cells)
        self.single[cell].append(cs)
        if self.prev_cell is not None:
            self.sequence[(self.prev_cell, cell)].append(cs)
        self.prev_cell = cell

    def predict_effect_at(self, cell, target_cell, prev_cell=None):
        """Check sequence table first (if prev_cell given), then single."""
        if prev_cell is not None and prev_cell >= 0:
            key = (prev_cell, cell)
            obs = self.sequence.get(key, [])
            if len(obs) >= 2:
                times = sum(1 for o in obs if target_cell in o)
                freq = times / len(obs)
                return freq > 0.5, freq

        obs = self.single.get(cell, [])
        if not obs:
            return False, 0.0
        times = sum(1 for o in obs if target_cell in o)
        freq = times / len(obs)
        return freq > 0.5, freq

    def num_observations(self, cell):
        return len(self.single.get(cell, []))

    def num_seq_observations(self, prev_cell, cell):
        return len(self.sequence.get((prev_cell, cell), []))


class CausalHypothesisTracker:
    """Detects co-occurring cell changes, generates disambiguation experiments."""

    def __init__(self, num_cells=64):
        self.num_cells = num_cells
        self.co_occurrence = np.zeros((num_cells, num_cells))
        self.activation_effects = {i: [] for i in range(num_cells)}
        self.pending_experiments = []

    def observe(self, cell, changed_cells):
        for i in range(len(changed_cells)):
            for j in range(i + 1, len(changed_cells)):
                ci, cj = changed_cells[i], changed_cells[j]
                self.co_occurrence[ci][cj] += 1
                self.co_occurrence[cj][ci] += 1
        self.activation_effects[cell].append(set(changed_cells))
        self._update_pending()

    def _update_pending(self):
        self.pending_experiments = []
        threshold = 3
        for i in range(self.num_cells):
            for j in range(i + 1, self.num_cells):
                if self.co_occurrence[i][j] >= threshold:
                    i_alone = any(
                        j not in eff for eff in self.activation_effects[i] if len(eff) > 0
                    )
                    if not i_alone and self.activation_effects[i]:
                        self.pending_experiments.append((i, j))
                    elif not self.activation_effects[i]:
                        self.pending_experiments.append((i, j))

                    j_alone = any(
                        i not in eff for eff in self.activation_effects[j] if len(eff) > 0
                    )
                    if not j_alone and self.activation_effects[j]:
                        self.pending_experiments.append((j, i))
                    elif not self.activation_effects[j]:
                        self.pending_experiments.append((j, i))

    def get_disambiguation_action(self, rng):
        if self.pending_experiments:
            idx = rng.randint(len(self.pending_experiments))
            return self.pending_experiments[idx][0]
        return None


class C1C2AgentV2:
    def __init__(self, num_cells=64):
        self.num_cells = num_cells
        self.model = TableWorldModel()
        self.hypothesis_tracker = CausalHypothesisTracker(num_cells)
        self.rng = np.random.RandomState(42)

        self.curiosity = np.ones(num_cells) / num_cells
        self.total_updates = 0
        self.disambiguation_count = 0

    def select_action(self):
        cell = self.hypothesis_tracker.get_disambiguation_action(self.rng)
        if cell is not None:
            self.disambiguation_count += 1
            return cell

        temp = 0.3
        s = self.curiosity - np.max(self.curiosity)
        p = np.exp(s / temp); p /= p.sum()
        return int(self.rng.choice(self.num_cells, p=p))

    def predict_effect_at_cells(self, cell, target_cells, prev_cell=None):
        """Returns (predicts_effect, confidence). Checks sequence table first."""
        for (r, c) in target_cells:
            tf = r * 8 + c
            effect, freq = self.model.predict_effect_at(cell, tf, prev_cell=prev_cell)
            if effect:
                return True, freq
        n = self.model.num_observations(cell)
        return False, min(1.0, n / 3.0)

    def learn(self, state_before, cell, state_after):
        changed_cells = _detect_changed_cells(state_before, state_after)
        self.model.record(cell, changed_cells)
        self.hypothesis_tracker.observe(cell, changed_cells)

        n = self.model.num_observations(cell)
        if n <= 1:
            surprise = 1.0 if changed_cells else 0.1
        else:
            prev = self.model.single[cell][:-1]
            this = frozenset(changed_cells)
            matches = sum(1 for p in prev if p == this)
            surprise = 1.0 - (matches / len(prev))
        self.curiosity[cell] = 0.9 * self.curiosity[cell] + 0.1 * surprise

        self.total_updates += 1

    def get_stats(self):
        return {
            'total_updates': self.total_updates,
            'cells_observed': sum(1 for v in self.model.single.values() if v),
            'sequences_observed': len(self.model.sequence),
            'disambiguation_count': self.disambiguation_count,
            'pending_experiments': len(self.hypothesis_tracker.pending_experiments),
        }


def _detect_changed_cells(state, next_state, num_cells=64):
    changed = []
    for idx in range(num_cells):
        r, c = idx // 8, idx % 8
        base = (r * 8 + c) * 7
        if np.argmax(state[base:base + 6]) != np.argmax(next_state[base:base + 6]):
            changed.append(idx)
    return changed
