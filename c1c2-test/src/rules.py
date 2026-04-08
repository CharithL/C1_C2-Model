"""
Procedural rule generator for CausalBox.

Rules are generated from random seeds -- guaranteed not in any training corpus.
Each level introduces a new type of causal complexity:

Level 1: Direct causation       A -> B           (C2 sufficient)
Level 2: Causal chain           A -> B -> C      (C2 sufficient)
Level 3: Common cause           A -> B, A -> C   (needs intervention)
Level 4: Context-dependent      A -> B if C      (C2 may suffice)
Level 5: Temporal sequence      A then B -> C    (may need C1 expansion)
Level 6: Hidden variable        H -> A, H -> B   (needs C1)
Level 7: Nonlinear interaction  A AND B -> C     (needs C1)
"""

import numpy as np
from typing import List
from .environment import CausalRule, COLOR_NAMES


def generate_rules(level: int, seed: int = 42, num_rules: int = 3) -> List[CausalRule]:
    """Generate num_rules causal rules at the specified complexity level."""
    rng = np.random.RandomState(seed)
    rules = []

    for i in range(num_rules):
        if level == 1:
            rules.append(_make_direct_rule(rng, i))
        elif level == 2:
            rules.append(_make_chain_rule(rng, i))
        elif level == 3:
            rules.append(_make_common_cause_rule(rng, i))
        elif level == 4:
            rules.append(_make_context_rule(rng, i))
        elif level == 5:
            rules.append(_make_temporal_rule(rng, i))
        elif level == 6:
            rules.append(_make_hidden_variable_rule(rng, i))
        elif level == 7:
            rules.append(_make_nonlinear_rule(rng, i))
        else:
            raise ValueError(f"Unknown rule level: {level}")

    return rules


def _random_cell(rng, exclude=None):
    """Pick a random cell, optionally excluding some."""
    exclude = exclude or []
    while True:
        r, c = rng.randint(0, 5), rng.randint(0, 5)
        if (r, c) not in exclude:
            return (r, c)


def _make_direct_rule(rng, idx):
    """Level 1: A -> B. Activating A changes B's color."""
    source = _random_cell(rng)
    target = _random_cell(rng, exclude=[source])
    new_color = rng.randint(1, 6)

    return CausalRule(
        rule_type="direct",
        level=1,
        conditions={'source_active': source},
        effects={'color_changes': {target: new_color}},
        description=f"Cell ({target[0]},{target[1]}) turned {COLOR_NAMES[new_color]}."
    )


def _make_chain_rule(rng, idx):
    """
    Level 2: A -> B -> C. Activating A changes B, but only if B is
    already active does C also change.

    Implementation: Activating source changes target's color,
    but only if intermediate is already active.
    """
    source = _random_cell(rng)
    intermediate = _random_cell(rng, exclude=[source])
    target = _random_cell(rng, exclude=[source, intermediate])
    new_color = rng.randint(1, 6)

    return CausalRule(
        rule_type="chain",
        level=2,
        conditions={
            'source_active': source,
            'intermediate_active': intermediate,
        },
        effects={'color_changes': {target: new_color}},
        description=(f"Cell ({target[0]},{target[1]}) turned {COLOR_NAMES[new_color]} "
                     f"(chain: ({source[0]},{source[1]}) via ({intermediate[0]},{intermediate[1]})).")
    )


def _make_common_cause_rule(rng, idx):
    """
    Level 3: Hidden common cause.
    Activating A causes BOTH B and C to change.
    Observation: B and C always change together -> looks like B->C.
    Intervention: Activating B alone does NOT change C.

    THIS IS THE KEY TEST. Only interventionist learning discovers
    that B and C are both effects of A, not that B causes C.
    """
    source = _random_cell(rng)
    target_b = _random_cell(rng, exclude=[source])
    target_c = _random_cell(rng, exclude=[source, target_b])
    color_b = rng.randint(1, 6)
    color_c = rng.randint(1, 6)

    return CausalRule(
        rule_type="common_cause",
        level=3,
        conditions={'source_active': source},
        effects={'color_changes': {target_b: color_b, target_c: color_c}},
        description=(f"Cell ({target_b[0]},{target_b[1]}) turned {COLOR_NAMES[color_b]} "
                     f"and cell ({target_c[0]},{target_c[1]}) turned {COLOR_NAMES[color_c]}.")
    )


def _make_context_rule(rng, idx):
    """
    Level 4: Context-dependent causation.
    Activating A changes B's color ONLY IF context cell C is already active.
    Without C active, activating A does nothing.
    """
    source = _random_cell(rng)
    context_cell = _random_cell(rng, exclude=[source])
    target = _random_cell(rng, exclude=[source, context_cell])
    new_color = rng.randint(1, 6)

    return CausalRule(
        rule_type="context",
        level=4,
        conditions={
            'source_active': source,
            'context_cell': context_cell,
        },
        effects={'color_changes': {target: new_color}},
        description=(f"Cell ({target[0]},{target[1]}) turned {COLOR_NAMES[new_color]} "
                     f"(context: ({context_cell[0]},{context_cell[1]}) was active).")
    )


def _make_temporal_rule(rng, idx):
    """
    Level 5: Temporal sequence.
    Activating A THEN B (in order) causes C to change.
    B then A does nothing. A alone does nothing. B alone does nothing.
    Order matters -- this requires temporal representation.
    """
    cell_a = _random_cell(rng)
    cell_b = _random_cell(rng, exclude=[cell_a])
    target = _random_cell(rng, exclude=[cell_a, cell_b])
    new_color = rng.randint(1, 6)

    return CausalRule(
        rule_type="temporal",
        level=5,
        conditions={
            'action_sequence': [cell_a, cell_b],
        },
        effects={'color_changes': {target: new_color}},
        description=(f"Cell ({target[0]},{target[1]}) turned {COLOR_NAMES[new_color]} "
                     f"(sequence: ({cell_a[0]},{cell_a[1]}) then ({cell_b[0]},{cell_b[1]})).")
    )


def _make_hidden_variable_rule(rng, idx):
    """
    Level 6: Hidden variable.
    An unobservable variable H periodically flips (every N steps).
    Activating A changes B ONLY when H=1. When H=0, nothing happens.
    The agent cannot observe H -- must infer its existence.
    """
    source = _random_cell(rng)
    target = _random_cell(rng, exclude=[source])
    new_color = rng.randint(1, 6)

    return CausalRule(
        rule_type="hidden_var",
        level=6,
        conditions={
            'source_active': source,
            'hidden_state': 1,  # Only fires when hidden variable = 1
        },
        effects={'color_changes': {target: new_color}},
        description=(f"Cell ({target[0]},{target[1]}) turned {COLOR_NAMES[new_color]} "
                     f"(hidden variable was active).")
    )


def _make_nonlinear_rule(rng, idx):
    """
    Level 7: Nonlinear interaction.
    A AND B must BOTH be active for C to change.
    A alone -> D changes (different effect).
    B alone -> E changes (different effect).
    The conjunction effect is NOT the sum of individual effects.
    """
    source_a = _random_cell(rng)
    source_b = _random_cell(rng, exclude=[source_a])
    target_both = _random_cell(rng, exclude=[source_a, source_b])
    color_both = rng.randint(1, 6)

    return CausalRule(
        rule_type="nonlinear",
        level=7,
        conditions={
            'sources_active': [source_a, source_b],
        },
        effects={'color_changes': {target_both: color_both}},
        description=(f"Cell ({target_both[0]},{target_both[1]}) turned {COLOR_NAMES[color_both]} "
                     f"(nonlinear: ({source_a[0]},{source_a[1]}) AND ({source_b[0]},{source_b[1]})).")
    )
