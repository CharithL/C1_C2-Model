"""
Agent 1: LLM Baseline (Text-Only, No Interaction).

The LLM receives a TEXT LOG of what happened in the environment.
It cannot act -- it only reads descriptions of state transitions.

This tests pure observational/statistical learning.
The LLM has access to the SAME information as the other agents
but cannot choose WHICH interventions to perform.

Implementation: Uses a simple heuristic-based text parser as a
stand-in for the LLM. This avoids the Ollama dependency for initial
testing while capturing the fundamental limitation: the baseline
can only learn from observation, not intervention.

The heuristic parser extracts co-occurrence statistics from the text
log -- exactly what an LLM's in-context learning would do (pattern
matching on token sequences), but without the overhead of running
a language model.
"""

import numpy as np
import re
from collections import defaultdict
from typing import Tuple, Optional


class LLMBaseline:
    """
    Text-based observational baseline.

    Parses the text log to build co-occurrence statistics:
    - Which cells change together? (correlation)
    - What activations lead to what effects? (conditional probability)

    Critical limitation: Cannot distinguish A->B from A->B,C (common cause)
    because it never intervenes to test B alone.
    """

    def __init__(self, state_dim=175, action_dim=25):
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Co-occurrence statistics extracted from text
        self.action_effect_counts = defaultdict(lambda: defaultdict(int))
        self.action_counts = defaultdict(int)
        self.trained = False

    def train_from_log(self, text_log: str):
        """
        Parse the text log and build co-occurrence statistics.
        This is what an LLM would do via in-context learning:
        extract patterns from the text.
        """
        lines = text_log.strip().split('\n')

        for line in lines:
            # Parse: "Step N: Activated cell (r,c). [effects]"
            action_match = re.search(r'Activated cell \((\d+),(\d+)\)', line)
            if not action_match:
                continue

            r, c = int(action_match.group(1)), int(action_match.group(2))
            action = r * 5 + c

            self.action_counts[action] += 1

            # Parse effects: "Cell (r,c) turned color"
            effects = re.findall(r'Cell \((\d+),(\d+)\) turned (\w+)', line)
            if effects:
                for er, ec, color in effects:
                    effect_key = f"{er},{ec},{color}"
                    self.action_effect_counts[action][effect_key] += 1

            # Also note "Nothing changed"
            if "Nothing changed" in line:
                self.action_effect_counts[action]['nothing'] += 1

        self.trained = True

    def predict(self, state: np.ndarray, action: int) -> np.ndarray:
        """
        Predict next state based on text-derived co-occurrence statistics.

        This prediction is necessarily limited because:
        1. It's based on correlation, not causation
        2. The log may not contain the specific intervention
        3. Common causes look identical to direct causation in text
        """
        # Start with current state as prediction (default: nothing changes)
        predicted = state.copy()

        # Account for the cell toggle (activating a cell flips its state bit)
        row, col = action // 5, action % 5
        state_idx = (row * 5 + col) * 7 + 6  # State bit is at position 6 within cell
        predicted[state_idx] = 1.0 - predicted[state_idx]

        if not self.trained or action not in self.action_effect_counts:
            return predicted

        # Find the most common effect for this action
        effects = self.action_effect_counts[action]
        total = self.action_counts.get(action, 1)

        color_map = {'black': 0, 'red': 1, 'blue': 2, 'green': 3,
                     'yellow': 4, 'white': 5}

        for effect_key, count in effects.items():
            if effect_key == 'nothing':
                continue

            prob = count / total
            if prob > 0.5:  # Only predict effects that happen >50% of time
                parts = effect_key.split(',')
                if len(parts) == 3:
                    er, ec, color_name = int(parts[0]), int(parts[1]), parts[2]
                    if color_name in color_map:
                        new_color = color_map[color_name]
                        # Modify the predicted observation
                        # Observation format: 5x5x7 flattened
                        # Position (er, ec) starts at index (er*5 + ec)*7
                        base_idx = (er * 5 + ec) * 7
                        # Set one-hot color
                        predicted[base_idx:base_idx + 6] = 0
                        predicted[base_idx + new_color] = 1

        return predicted

    def predict_from_log(self, text_log: str, action_cell: Tuple[int, int],
                         current_state: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Full prediction pipeline: parse log (if needed) then predict.
        Returns (predicted_state, confidence).
        """
        if not self.trained:
            self.train_from_log(text_log)

        r, c = action_cell
        action = r * 5 + c
        predicted = self.predict(current_state, action)

        # Confidence based on how many times we've seen this action
        n_obs = self.action_counts.get(action, 0)
        confidence = min(1.0, n_obs / 10.0)  # Max confidence after 10 observations

        return predicted, confidence

    def get_stats(self) -> dict:
        """Return agent statistics."""
        return {
            'total_actions_observed': sum(self.action_counts.values()),
            'unique_actions_seen': len(self.action_counts),
            'trained': self.trained,
        }
