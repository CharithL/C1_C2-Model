"""
CausalBox: A 5x5 grid environment with hidden causal rules.

Each cell has:
- A color (0-5, mapped to: black, red, blue, green, yellow, white)
- A state (0=inactive, 1=active)

The agent can:
- ACTIVATE(row, col): Toggle a cell's state
- OBSERVE: See the full grid state

Hidden causal rules (examples):
- Simple:  "Activating (2,3) always turns (4,1) green"
- Chain:   "Activating (1,0) THEN (2,3) turns (4,1) green" (order matters)
- Confound: "(2,3) and (4,1) both activate when (0,0) is activated"
            (looks like (2,3)->(4,1) but actually (0,0)->both)
- Context:  "Activating (2,3) turns (4,1) green ONLY IF (3,3) is already active"
"""

import numpy as np
import copy
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict


COLOR_NAMES = ['black', 'red', 'blue', 'green', 'yellow', 'white']


@dataclass
class CausalRule:
    """A single hidden causal rule in the environment."""
    rule_type: str          # "direct", "chain", "common_cause", "context",
                            # "temporal", "hidden_var", "nonlinear"
    level: int              # 1-7 complexity
    conditions: Dict        # What must be true for the rule to fire
    effects: Dict           # What changes when the rule fires
    description: str        # Human-readable description for logging


class CausalBox:
    """
    5x5 grid environment with hidden causal rules.

    The agent sees:     grid colors and states
    The agent can do:   activate any cell
    The agent cannot see: the causal rules themselves

    After each action, all rules are evaluated and effects applied.
    The agent must DISCOVER the rules through intervention.
    """

    def __init__(self, rules: List[CausalRule], seed: int = 42):
        self.grid_size = 5
        self.num_colors = 6
        self.rng = np.random.RandomState(seed)
        self.rules = rules
        # Hidden variable state for Level 6 rules
        self.hidden_var = 0
        self.hidden_var_period = 5  # Flips every N steps
        # Temporal buffer for Level 5 rules
        self.recent_actions = []
        self.reset()

    def reset(self) -> np.ndarray:
        """Reset grid to initial random state."""
        self.colors = self.rng.randint(0, self.num_colors,
                                       (self.grid_size, self.grid_size))
        self.states = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.step_count = 0
        self.history = []
        self.recent_actions = []
        self.hidden_var = 0
        return self._get_observation()

    def step(self, action: Tuple[int, int]) -> Tuple[np.ndarray, dict]:
        """
        Activate a cell and apply all causal rules.
        Returns: (new_observation, info_dict)
        """
        row, col = action
        state_before = self._get_observation().copy()

        # Toggle the activated cell
        self.states[row, col] = 1 - self.states[row, col]

        # Track recent actions for temporal rules
        self.recent_actions.append((row, col))
        if len(self.recent_actions) > 10:
            self.recent_actions = self.recent_actions[-10:]

        # Update hidden variable (periodic flip for Level 6)
        if self.step_count > 0 and self.step_count % self.hidden_var_period == 0:
            self.hidden_var = 1 - self.hidden_var

        # Apply all causal rules
        effects_fired = []
        for rule in self.rules:
            if self._check_conditions(rule, (row, col)):
                self._apply_effects(rule)
                effects_fired.append(rule.description)

        state_after = self._get_observation()
        self.step_count += 1
        self.history.append({
            'step': self.step_count,
            'action': action,
            'state_before': state_before,
            'state_after': state_after,
            'effects': effects_fired
        })

        return state_after, {'effects': effects_fired}

    def _get_observation(self) -> np.ndarray:
        """Return flattened grid state: colors + activation states."""
        # One-hot encode colors (5x5x6) + binary states (5x5x1) = 175 dims
        color_onehot = np.eye(self.num_colors)[self.colors]   # 5x5x6
        states_expanded = self.states[:, :, np.newaxis]        # 5x5x1
        obs = np.concatenate([color_onehot, states_expanded], axis=-1)  # 5x5x7
        return obs.flatten().astype(np.float32)  # 175 dims

    def _check_conditions(self, rule: CausalRule, current_action: Tuple[int, int]) -> bool:
        """Check if a rule's conditions are met given the current action."""
        conditions = rule.conditions

        if rule.rule_type == "direct":
            # Level 1: Fire if the source cell was just activated
            source = conditions['source_active']
            return current_action == source and self.states[source[0], source[1]] == 1

        elif rule.rule_type == "chain":
            # Level 2: Fire if intermediate is active AND source was just activated
            source = conditions['source_active']
            intermediate = conditions.get('intermediate_active')
            if current_action != source:
                return False
            if self.states[source[0], source[1]] != 1:
                return False
            if intermediate and self.states[intermediate[0], intermediate[1]] != 1:
                return False
            return True

        elif rule.rule_type == "common_cause":
            # Level 3: Fire if the source cell was just activated
            # Both targets change from the SAME source
            source = conditions['source_active']
            return current_action == source and self.states[source[0], source[1]] == 1

        elif rule.rule_type == "context":
            # Level 4: Fire if source activated AND context cell is already active
            source = conditions['source_active']
            context_cell = conditions['context_cell']
            return (current_action == source
                    and self.states[source[0], source[1]] == 1
                    and self.states[context_cell[0], context_cell[1]] == 1)

        elif rule.rule_type == "temporal":
            # Level 5: Fire if specific sequence of actions occurred
            required_seq = conditions['action_sequence']
            if len(self.recent_actions) < len(required_seq):
                return False
            recent = self.recent_actions[-len(required_seq):]
            return recent == required_seq

        elif rule.rule_type == "hidden_var":
            # Level 6: Fire if source activated AND hidden variable is in correct state
            source = conditions['source_active']
            required_hidden = conditions['hidden_state']
            return (current_action == source
                    and self.states[source[0], source[1]] == 1
                    and self.hidden_var == required_hidden)

        elif rule.rule_type == "nonlinear":
            # Level 7: Fire only if BOTH sources are active simultaneously
            sources = conditions['sources_active']
            if current_action not in sources:
                return False
            return all(self.states[s[0], s[1]] == 1 for s in sources)

        return False

    def _apply_effects(self, rule: CausalRule) -> None:
        """Apply a rule's effects to the grid."""
        for (r, c), new_color in rule.effects.get('color_changes', {}).items():
            self.colors[r, c] = new_color
        for (r, c), new_state in rule.effects.get('state_changes', {}).items():
            self.states[r, c] = new_state

    def get_text_log(self) -> str:
        """Generate text description of history for LLM baseline."""
        lines = []
        for entry in self.history:
            r, c = entry['action']
            line = f"Step {entry['step']}: Activated cell ({r},{c})."
            if entry['effects']:
                line += " " + "; ".join(entry['effects'])
            else:
                line += " Nothing changed."
            lines.append(line)
        return "\n".join(lines)

    def copy(self) -> 'CausalBox':
        """Create a deep copy of the environment for testing predictions."""
        new_env = CausalBox.__new__(CausalBox)
        new_env.grid_size = self.grid_size
        new_env.num_colors = self.num_colors
        new_env.rng = np.random.RandomState(self.rng.randint(0, 2**31))
        new_env.rules = self.rules  # Rules are read-only, safe to share
        new_env.colors = self.colors.copy()
        new_env.states = self.states.copy()
        new_env.step_count = self.step_count
        new_env.history = []  # Don't copy history
        new_env.recent_actions = list(self.recent_actions)
        new_env.hidden_var = self.hidden_var
        new_env.hidden_var_period = self.hidden_var_period
        return new_env
