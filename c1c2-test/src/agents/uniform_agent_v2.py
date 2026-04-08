"""
Uniform Agent V2 — Sequential table, random action selection. No curiosity.
"""

import numpy as np
from collections import defaultdict


class TableWorldModel:
    def __init__(self):
        self.single = defaultdict(list)
        self.sequence = defaultdict(list)
        self.prev_cell = None

    def record(self, cell, changed_cells):
        cs = frozenset(changed_cells)
        self.single[cell].append(cs)
        if self.prev_cell is not None:
            self.sequence[(self.prev_cell, cell)].append(cs)
        self.prev_cell = cell

    def predict_effect_at(self, cell, target_cell, prev_cell=None):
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


class UniformAgentV2:
    def __init__(self, num_cells=64):
        self.num_cells = num_cells
        self.model = TableWorldModel()
        self.total_updates = 0

    def select_action(self):
        return int(np.random.randint(0, self.num_cells))

    def predict_effect_at_cells(self, cell, target_cells, prev_cell=None):
        for (r, c) in target_cells:
            tf = r * 8 + c
            effect, freq = self.model.predict_effect_at(cell, tf, prev_cell=prev_cell)
            if effect:
                return True, freq
        n = self.model.num_observations(cell)
        return False, min(1.0, n / 3.0)

    def learn(self, state_before, cell, state_after):
        changed = []
        for idx in range(self.num_cells):
            r, c = idx // 8, idx % 8
            base = (r * 8 + c) * 7
            if np.argmax(state_before[base:base + 6]) != np.argmax(state_after[base:base + 6]):
                changed.append(idx)
        self.model.record(cell, changed)
        self.total_updates += 1

    def get_stats(self):
        return {
            'total_updates': self.total_updates,
            'cells_observed': sum(1 for v in self.model.single.values() if v),
            'sequences_observed': len(self.model.sequence),
        }
