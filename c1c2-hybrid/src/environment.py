"""
CausalBox V2: flat 1D environment with arbitrary num_cells.

Each step: activate one cell (flat integer index), observe which cells change.
Tracks prev_action for order-dependent and interaction rules.
Colors randomize each step so effects are always visible.

State layout: num_cells * 7 dims (6 color one-hot + 1 state bit per cell).
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict

COLOR_NAMES = ['black', 'red', 'blue', 'green', 'yellow', 'white']


@dataclass
class CausalRule:
    rule_type: str
    level: int
    conditions: Dict  # values are flat integer cell indices
    effects: Dict     # color_changes: {flat_cell_idx: new_color}
    description: str
    tests_causal_confusion: str = ""


class CausalBoxV2:
    def __init__(self, rules: List[CausalRule], seed: int = 42, num_cells: int = 8):
        self.num_cells = num_cells
        self.num_colors = 6
        self.rng = np.random.RandomState(seed)
        self.rules = rules
        self.reset()

    def reset(self) -> np.ndarray:
        # Flat 1D arrays
        self.colors = self.rng.randint(0, self.num_colors, self.num_cells)
        self.states = np.zeros(self.num_cells, dtype=int)
        self.step_count = 0
        self.prev_action = None
        self.history = []
        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, dict]:
        cell = int(action)

        # 1. Fresh random colors each step
        self.colors = self.rng.randint(0, self.num_colors, self.num_cells)
        # 2. Observation AFTER reset, BEFORE action
        state_before = self._get_observation().copy()

        # 3. Activate + apply rules
        self.states[cell] = 1

        effects_fired = []
        for rule in self.rules:
            if self._check_conditions(rule, cell):
                self._apply_effects(rule)
                effects_fired.append(rule.description)

        # 4. Observation AFTER action
        state_after = self._get_observation()

        # 5. Reset activations, update prev_action
        self.states = np.zeros(self.num_cells, dtype=int)
        self.prev_action = cell

        self.step_count += 1
        self.history.append({
            'step': self.step_count,
            'action': cell,
            'state_before': state_before,
            'state_after': state_after,
            'effects': effects_fired,
        })

        return state_after, {'effects': effects_fired, 'state_before': state_before}

    def _get_observation(self) -> np.ndarray:
        """num_cells * 7 = 6 color one-hot + 1 state bit per cell."""
        color_onehot = np.eye(self.num_colors)[self.colors]        # (num_cells, 6)
        states_col = self.states[:, np.newaxis].astype(np.float32)  # (num_cells, 1)
        obs = np.concatenate([color_onehot, states_col], axis=-1)   # (num_cells, 7)
        return obs.flatten().astype(np.float32)

    def _check_conditions(self, rule, cell: int) -> bool:
        """All cell references are flat integer indices."""
        cond = rule.conditions
        rt = rule.rule_type

        if rt == "common_cause":
            return cell == cond['source']

        elif rt == "ordered_pair":
            return (self.prev_action == cond['first'] and cell == cond['second'])

        elif rt == "confounded_pair":
            return cell == cond['cause_1'] or cell == cond['cause_2']

        elif rt == "interaction":
            return (self.prev_action == cond['cell_1'] and cell == cond['cell_2']) or \
                   (self.prev_action == cond['cell_2'] and cell == cond['cell_1'])

        elif rt == "suppression":
            if cell == cond['cell_1']:
                return self.prev_action != cond['cell_2']
            if cell == cond['cell_2']:
                return self.prev_action != cond['cell_1']
            return False

        return False

    def _apply_effects(self, rule):
        for cell_idx, new_color in rule.effects.get('color_changes', {}).items():
            self.colors[cell_idx] = new_color

    def get_text_log(self) -> str:
        lines = []
        for entry in self.history:
            line = f"Step {entry['step']}: Activated cell {entry['action']}."
            if entry['effects']:
                line += " " + "; ".join(entry['effects'])
            else:
                line += " Nothing changed."
            lines.append(line)
        return "\n".join(lines)

    def copy(self) -> 'CausalBoxV2':
        new_env = CausalBoxV2.__new__(CausalBoxV2)
        new_env.num_cells = self.num_cells
        new_env.num_colors = self.num_colors
        new_env.rng = np.random.RandomState(self.rng.randint(0, 2**31))
        new_env.rules = self.rules
        new_env.colors = self.colors.copy()
        new_env.states = self.states.copy()
        new_env.step_count = self.step_count
        new_env.prev_action = self.prev_action
        new_env.history = []
        return new_env
