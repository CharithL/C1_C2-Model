"""
CausalBox V2: 8x8 grid with single-cell actions.

64 cells, 64 possible actions. Each step: activate one cell, observe effects.
Tracks prev_action for order-dependent and interaction rules.
Colors randomize each step so effects are always visible.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict

COLOR_NAMES = ['black', 'red', 'blue', 'green', 'yellow', 'white']


@dataclass
class CausalRule:
    rule_type: str
    level: int
    conditions: Dict
    effects: Dict
    description: str
    tests_causal_confusion: str = ""


class CausalBoxV2:
    def __init__(self, rules: List[CausalRule], seed: int = 42):
        self.grid_size = 8
        self.num_colors = 6
        self.num_cells = self.grid_size ** 2
        self.rng = np.random.RandomState(seed)
        self.rules = rules
        self.reset()

    def reset(self) -> np.ndarray:
        self.colors = self.rng.randint(0, self.num_colors,
                                       (self.grid_size, self.grid_size))
        self.states = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.step_count = 0
        self.prev_action = None  # Track previous cell for order/interaction rules
        self.history = []
        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, dict]:
        row, col = action // self.grid_size, action % self.grid_size
        cell = (row, col)

        # 1. Fresh random colors
        self.colors = self.rng.randint(0, self.num_colors,
                                       (self.grid_size, self.grid_size))
        # 2. Observation AFTER reset, BEFORE action
        state_before = self._get_observation().copy()

        # 3. Activate + apply rules
        self.states[row, col] = 1

        effects_fired = []
        for rule in self.rules:
            if self._check_conditions(rule, cell):
                self._apply_effects(rule)
                effects_fired.append(rule.description)

        # 4. Observation AFTER action
        state_after = self._get_observation()

        # 5. Reset activations, update prev_action
        self.states = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.prev_action = cell

        self.step_count += 1
        self.history.append({
            'step': self.step_count,
            'action': cell,
            'state_before': state_before,
            'state_after': state_after,
            'effects': effects_fired
        })

        return state_after, {'effects': effects_fired, 'state_before': state_before}

    def _get_observation(self) -> np.ndarray:
        color_onehot = np.eye(self.num_colors)[self.colors]
        states_expanded = self.states[:, :, np.newaxis]
        obs = np.concatenate([color_onehot, states_expanded], axis=-1)
        return obs.flatten().astype(np.float32)

    def _check_conditions(self, rule, cell):
        cond = rule.conditions
        rt = rule.rule_type

        if rt == "common_cause":
            return cell == cond['source']

        elif rt == "ordered_pair":
            # Fires only if prev_action was 'first' AND current is 'second'
            return (self.prev_action == cond['first'] and cell == cond['second'])

        elif rt == "confounded_pair":
            return cell == cond['cause_1'] or cell == cond['cause_2']

        elif rt == "interaction":
            # Fires only if prev_action was the other required cell
            return (self.prev_action == cond['cell_1'] and cell == cond['cell_2']) or \
                   (self.prev_action == cond['cell_2'] and cell == cond['cell_1'])

        elif rt == "suppression":
            # A alone -> effect. But if prev was B (or vice versa), suppress.
            if cell == cond['cell_1']:
                if self.prev_action == cond['cell_2']:
                    return False  # Suppressed
                return True
            if cell == cond['cell_2']:
                if self.prev_action == cond['cell_1']:
                    return False  # Suppressed
                return True
            return False

        return False

    def _apply_effects(self, rule):
        for (r, c), new_color in rule.effects.get('color_changes', {}).items():
            self.colors[r, c] = new_color

    def get_text_log(self) -> str:
        lines = []
        for entry in self.history:
            r, c = entry['action']
            line = f"Step {entry['step']}: Activated ({r},{c})."
            if entry['effects']:
                line += " " + "; ".join(entry['effects'])
            else:
                line += " Nothing changed."
            lines.append(line)
        return "\n".join(lines)

    def copy(self) -> 'CausalBoxV2':
        new_env = CausalBoxV2.__new__(CausalBoxV2)
        new_env.grid_size = self.grid_size
        new_env.num_colors = self.num_colors
        new_env.num_cells = self.num_cells
        new_env.rng = np.random.RandomState(self.rng.randint(0, 2**31))
        new_env.rules = self.rules
        new_env.colors = self.colors.copy()
        new_env.states = self.states.copy()
        new_env.step_count = self.step_count
        new_env.prev_action = self.prev_action
        new_env.history = []
        return new_env
