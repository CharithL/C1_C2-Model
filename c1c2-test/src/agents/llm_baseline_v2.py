"""
LLM Baseline V2 — Text co-occurrence parser. Single-cell actions.

Builds correlational statistics from the text log.
For confusion tests, always answers based on correlation:
  - If cell X has been associated with target changing -> "effect"
  - If cells X and Y always change together -> "Y changes when X activated"
This is the observational/correlational baseline that should fail on
negative confusion tests where the correlational answer is wrong.
"""

import numpy as np
import re
from collections import defaultdict


class LLMBaselineV2:
    def __init__(self):
        # cell -> set of flat cell indices that changed when this cell was activated
        self.cell_effects = defaultdict(set)
        # cell -> count of activations
        self.cell_counts = defaultdict(int)
        # effect co-occurrence: if T1 and T2 always change together,
        # the LLM infers "T1 causes T2"
        self.effect_cooccur = defaultdict(set)  # cell -> set of cells that co-change
        self.trained = False

    def train_from_log(self, text_log: str):
        lines = text_log.strip().split('\n') if text_log.strip() else []
        for line in lines:
            m = re.search(r'Activated \((\d+),(\d+)\)', line)
            if not m:
                continue
            r, c = int(m.group(1)), int(m.group(2))
            cell = r * 8 + c
            self.cell_counts[cell] += 1

            effects = re.findall(r'\((\d+),(\d+)\) turned (\w+)', line)
            effect_cells = set()
            for er, ec, _ in effects:
                ef = int(er) * 8 + int(ec)
                self.cell_effects[cell].add(ef)
                effect_cells.add(ef)

            # Track co-occurrence among effect cells
            for ef in effect_cells:
                self.effect_cooccur[ef].update(effect_cells - {ef})

        self.trained = True

    def predict_confusion(self, text_log, test, current_state):
        """
        Correlational prediction. The LLM reasons:
        1. Has this cell directly caused the target to change? -> yes = effect
        2. Does the target always co-occur with the activated cell in effects? -> yes = effect
        3. Otherwise -> no effect

        This produces the WRONG answer on negative tests by design.
        """
        if not self.trained:
            self.train_from_log(text_log)

        cell = test.test_action
        targets = test.target_cells or []

        # Direct: has activating this cell ever caused target to change?
        for (r, c) in targets:
            tf = r * 8 + c
            if tf in self.cell_effects.get(cell, set()):
                return True

        # Co-occurrence: is the activated cell itself an effect that always
        # co-occurs with the target? (e.g., T1 and T2 always change together,
        # so activating T1 -> LLM predicts T2 changes)
        for (r, c) in targets:
            tf = r * 8 + c
            # Check: does cell (as a flat index) co-occur with target in effects?
            cell_r, cell_c = cell // 8, cell % 8
            cell_flat = cell_r * 8 + cell_c
            if tf in self.effect_cooccur.get(cell_flat, set()):
                return True

        return False

    def predict_effect_at_cells(self, cell, target_cells, prev_cell=None):
        return False, 0.0

    def get_stats(self):
        return {
            'cells_observed': len(self.cell_counts),
            'trained': self.trained,
        }
