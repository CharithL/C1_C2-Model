"""
Expandable table world model.

Starts minimal (single-cell table only) and expands when triggered.
Expansion slots are registered but inactive until enabled.

Levels of representation:
- Level 0 (always active): single cell -> effects
- Level 1 (sequential): (prev_cell, curr_cell) -> effects
- Level 2 (context): (curr_cell, context_hash) -> effects
- Level 3 (spatial): (curr_cell, neighbor_state_hash) -> effects
"""

from collections import defaultdict


class ExpandableTableModel:
    def __init__(self, num_cells: int = 64):
        self.num_cells = num_cells

        # Level 0: Always active
        self.single_table = defaultdict(list)  # cell -> [frozenset(changed)]

        # Level 1: Sequential (activated by C1 expansion)
        self.sequence_table = defaultdict(list)  # (prev, curr) -> [frozenset]
        self.sequence_enabled = False

        # Level 2: Context (activated by C1 expansion)
        self.context_table = defaultdict(list)  # (curr, context_hash) -> [frozenset]
        self.context_enabled = False

        # Level 3: Spatial (activated by C1 expansion)
        self.spatial_table = defaultdict(list)
        self.spatial_enabled = False

        # Tracking
        self.prev_cell = None
        self.expansion_history = []
        self.total_observations = 0

    def record(self, cell: int, changed_cells: set, context: dict = None):
        """Record an observation. Writes to all currently active tables."""
        frozen = frozenset(changed_cells)
        self.total_observations += 1

        # Always record single
        self.single_table[cell].append(frozen)

        # Record sequence if enabled
        if self.sequence_enabled and self.prev_cell is not None:
            self.sequence_table[(self.prev_cell, cell)].append(frozen)

        # Record context if enabled
        if self.context_enabled and context:
            ctx_key = (cell, self._hash_context(context))
            self.context_table[ctx_key].append(frozen)

        self.prev_cell = cell

    def predict(self, cell: int, target: int = None, prev_cell: int = None,
                context: dict = None) -> tuple:
        """
        Predict whether activating cell causes target to change.
        Checks most specific table first, falls back to less specific.
        Returns: (predicts_effect: bool, confidence: float, source: str)

        If target is None, this is a no-op stub returning a default.
        """
        if target is None:
            return False, 0.0, "no_target"

        # Check sequence table first (most specific)
        if self.sequence_enabled and prev_cell is not None:
            key = (prev_cell, cell)
            if key in self.sequence_table and len(self.sequence_table[key]) >= 2:
                times = sum(1 for obs in self.sequence_table[key] if target in obs)
                freq = times / len(self.sequence_table[key])
                return freq > 0.5, freq, "sequence"

        # Check context table
        if self.context_enabled and context:
            ctx_key = (cell, self._hash_context(context))
            if ctx_key in self.context_table and len(self.context_table[ctx_key]) >= 2:
                times = sum(1 for obs in self.context_table[ctx_key] if target in obs)
                freq = times / len(self.context_table[ctx_key])
                return freq > 0.5, freq, "context"

        # Fallback to single table
        if cell in self.single_table and len(self.single_table[cell]) >= 1:
            times = sum(1 for obs in self.single_table[cell] if target in obs)
            freq = times / len(self.single_table[cell])
            return freq > 0.5, freq, "single"

        return False, 0.0, "unseen"

    def enable_expansion(self, expansion_type: str, reason: str) -> bool:
        """Enable an expansion slot. One-way: cannot be disabled."""
        if expansion_type == "sequential" and not self.sequence_enabled:
            self.sequence_enabled = True
            self.expansion_history.append({
                'type': 'sequential', 'reason': reason,
                'step': self.total_observations
            })
            return True
        elif expansion_type == "context" and not self.context_enabled:
            self.context_enabled = True
            self.expansion_history.append({
                'type': 'context', 'reason': reason,
                'step': self.total_observations
            })
            return True
        elif expansion_type == "spatial" and not self.spatial_enabled:
            self.spatial_enabled = True
            self.expansion_history.append({
                'type': 'spatial', 'reason': reason,
                'step': self.total_observations
            })
            return True
        return False

    def get_active_expansions(self) -> list:
        """Return list of currently active expansion types."""
        active = ["single"]
        if self.sequence_enabled:
            active.append("sequential")
        if self.context_enabled:
            active.append("context")
        if self.spatial_enabled:
            active.append("spatial")
        return active

    def _hash_context(self, context: dict) -> int:
        return hash(frozenset(context.items()))
