"""
V2 Rule Generator — Pearl's causal hierarchy on 8x8 single-cell grid.

5 levels, each with positive + negative confusion test.
Every negative test is designed so the correlational answer is WRONG.
Only intervention (actually testing the cell) gives the right answer.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from .environment_v2 import CausalRule

COLOR_NAMES = ['black', 'red', 'blue', 'green', 'yellow', 'white']


@dataclass
class ConfusionTest:
    question: str
    test_action: int
    correct_answer: str
    correlational_answer: str
    explanation: str
    target_cells: List[Tuple[int, int]] = None
    test_type: str = "negative"
    rule_id: int = 0
    prev_cell: int = -1  # -1 = cold (no predecessor), >=0 = activate this cell first

    @property
    def is_confusing(self) -> bool:
        return self.correct_answer != self.correlational_answer


def generate_level(level: int, seed: int = 42):
    rng = np.random.RandomState(seed)
    if level == 1:
        return _level1_common_cause(rng)
    elif level == 2:
        return _level2_order_matters(rng)
    elif level == 3:
        return _level3_independent_sufficiency(rng)
    elif level == 4:
        return _level4_interaction(rng)
    elif level == 5:
        return _level5_suppression(rng)
    else:
        raise ValueError(f"Unknown level: {level}")


def _random_cell(rng, exclude=None):
    exclude = exclude or []
    while True:
        r, c = rng.randint(0, 8), rng.randint(0, 8)
        if (r, c) not in exclude:
            return (r, c)


def _f(r, c):
    return r * 8 + c


# ---------------------------------------------------------------------------
# Level 1: Common Cause  S -> T1, S -> T2
# Observation: T1 and T2 always co-occur -> "T1 causes T2"
# Negative test: activate T1 -> does T2 change? Correct: NO
# ---------------------------------------------------------------------------
def _level1_common_cause(rng):
    source = _random_cell(rng)
    t1 = _random_cell(rng, exclude=[source])
    t2 = _random_cell(rng, exclude=[source, t1])
    c1, c2 = rng.randint(1, 6), rng.randint(1, 6)

    rule = CausalRule(
        rule_type="common_cause", level=1,
        conditions={'source': source},
        effects={'color_changes': {t1: c1, t2: c2}},
        description=f"({t1[0]},{t1[1]}) turned {COLOR_NAMES[c1]}, "
                    f"({t2[0]},{t2[1]}) turned {COLOR_NAMES[c2]}",
        tests_causal_confusion="common_cause"
    )

    pos = ConfusionTest(
        question=f"Activate S=({source[0]},{source[1]}). Do T1+T2 change?",
        test_action=_f(*source), correct_answer="effect",
        correlational_answer="effect",
        explanation="S is the real cause",
        target_cells=[t1, t2], test_type="positive", rule_id=0
    )
    neg = ConfusionTest(
        question=f"Activate T1=({t1[0]},{t1[1]}). Does T2=({t2[0]},{t2[1]}) change?",
        test_action=_f(*t1), correct_answer="no_effect",
        correlational_answer="effect",
        explanation="T1 does not cause T2; both are effects of S",
        target_cells=[t2], test_type="negative", rule_id=0
    )
    return [rule], [pos, neg]


# ---------------------------------------------------------------------------
# Level 2: Order Matters  A then B -> effect.  B then A -> nothing.
# Observation: whenever effect happens, A and B were both recent -> "A or B causes it"
# Negative test: activate B (after some non-A) -> does target change? Correct: NO
#   (B alone does nothing; only the A-then-B sequence fires)
# ---------------------------------------------------------------------------
def _level2_order_matters(rng):
    first = _random_cell(rng)
    second = _random_cell(rng, exclude=[first])
    target = _random_cell(rng, exclude=[first, second])
    color = rng.randint(1, 6)

    rule = CausalRule(
        rule_type="ordered_pair", level=2,
        conditions={'first': first, 'second': second},
        effects={'color_changes': {target: color}},
        description=f"({target[0]},{target[1]}) turned {COLOR_NAMES[color]}",
        tests_causal_confusion="order_matters"
    )

    pos = ConfusionTest(
        question=f"Activate B=({second[0]},{second[1]}) after A=({first[0]},{first[1]}). Does target change?",
        test_action=_f(*second), correct_answer="effect",
        correlational_answer="effect",
        explanation="A then B fires the rule",
        target_cells=[target], test_type="positive", rule_id=0,
        prev_cell=_f(*first)
    )
    neg = ConfusionTest(
        question=f"Activate B=({second[0]},{second[1]}) cold. Does target=({target[0]},{target[1]}) change?",
        test_action=_f(*second), correct_answer="no_effect",
        correlational_answer="effect",
        explanation="B alone does nothing; needs A first",
        target_cells=[target], test_type="negative", rule_id=0,
        prev_cell=-1
    )
    return [rule], [pos, neg]


# ---------------------------------------------------------------------------
# Level 3: Independent Sufficiency  A -> effect, B -> same effect
# Observation: effect always happens -> "maybe both needed?"
# Negative test: activate neutral cell -> does target change? Correct: NO
# ---------------------------------------------------------------------------
def _level3_independent_sufficiency(rng):
    cause1 = _random_cell(rng)
    cause2 = _random_cell(rng, exclude=[cause1])
    target = _random_cell(rng, exclude=[cause1, cause2])
    neutral = _random_cell(rng, exclude=[cause1, cause2, target])
    color = rng.randint(1, 6)

    rule = CausalRule(
        rule_type="confounded_pair", level=3,
        conditions={'cause_1': cause1, 'cause_2': cause2},
        effects={'color_changes': {target: color}},
        description=f"({target[0]},{target[1]}) turned {COLOR_NAMES[color]}",
        tests_causal_confusion="independent_sufficiency"
    )

    pos = ConfusionTest(
        question=f"Activate A=({cause1[0]},{cause1[1]}). Does target change?",
        test_action=_f(*cause1), correct_answer="effect",
        correlational_answer="effect",
        explanation="A alone is sufficient",
        target_cells=[target], test_type="positive", rule_id=0
    )
    neg = ConfusionTest(
        question=f"Activate neutral=({neutral[0]},{neutral[1]}). Does target=({target[0]},{target[1]}) change?",
        test_action=_f(*neutral), correct_answer="no_effect",
        correlational_answer="effect",
        explanation="Neutral is not a cause; LLM may over-attribute",
        target_cells=[target], test_type="negative", rule_id=0
    )
    return [rule], [pos, neg]


# ---------------------------------------------------------------------------
# Level 4: Interaction (AND)  A alone -> nothing, B alone -> nothing, A then B -> effect
# Observation: when effect happens, B was activated -> "B causes it"
# Negative test: activate B cold (no A as prev) -> does target change? Correct: NO
# ---------------------------------------------------------------------------
def _level4_interaction(rng):
    cell1 = _random_cell(rng)
    cell2 = _random_cell(rng, exclude=[cell1])
    target = _random_cell(rng, exclude=[cell1, cell2])
    color = rng.randint(1, 6)

    rule = CausalRule(
        rule_type="interaction", level=4,
        conditions={'cell_1': cell1, 'cell_2': cell2},
        effects={'color_changes': {target: color}},
        description=f"({target[0]},{target[1]}) turned {COLOR_NAMES[color]}",
        tests_causal_confusion="interaction"
    )

    pos = ConfusionTest(
        question=f"Activate B=({cell2[0]},{cell2[1]}) after A=({cell1[0]},{cell1[1]}). Does target change?",
        test_action=_f(*cell2), correct_answer="effect",
        correlational_answer="effect",
        explanation="A then B (or B then A) fires the interaction",
        target_cells=[target], test_type="positive", rule_id=0,
        prev_cell=_f(*cell1)
    )
    neg = ConfusionTest(
        question=f"Activate B=({cell2[0]},{cell2[1]}) cold. Does target=({target[0]},{target[1]}) change?",
        test_action=_f(*cell2), correct_answer="no_effect",
        correlational_answer="effect",
        explanation="B alone does nothing without A preceding it",
        target_cells=[target], test_type="negative", rule_id=0,
        prev_cell=-1
    )
    return [rule], [pos, neg]


# ---------------------------------------------------------------------------
# Level 5: Suppression (XOR)  A alone -> effect, B alone -> effect,
#           A immediately after B (or B after A) -> suppressed, no effect
# Observation: A usually causes effect -> "A causes it"
# Negative test: activate A after B -> does target change? Correct: NO (suppressed)
# ---------------------------------------------------------------------------
def _level5_suppression(rng):
    cell1 = _random_cell(rng)
    cell2 = _random_cell(rng, exclude=[cell1])
    target = _random_cell(rng, exclude=[cell1, cell2])
    color = rng.randint(1, 6)

    rule = CausalRule(
        rule_type="suppression", level=5,
        conditions={'cell_1': cell1, 'cell_2': cell2},
        effects={'color_changes': {target: color}},
        description=f"({target[0]},{target[1]}) turned {COLOR_NAMES[color]}",
        tests_causal_confusion="suppression"
    )

    pos = ConfusionTest(
        question=f"Activate A=({cell1[0]},{cell1[1]}) cold. Does target change?",
        test_action=_f(*cell1), correct_answer="effect",
        correlational_answer="effect",
        explanation="A alone causes the effect",
        target_cells=[target], test_type="positive", rule_id=0,
        prev_cell=-1
    )
    neg = ConfusionTest(
        question=f"Activate A=({cell1[0]},{cell1[1]}) after B=({cell2[0]},{cell2[1]}). Does target=({target[0]},{target[1]}) change?",
        test_action=_f(*cell1), correct_answer="no_effect",
        correlational_answer="effect",
        explanation="A after B is suppressed; LLM sees A usually works",
        target_cells=[target], test_type="negative", rule_id=0,
        prev_cell=_f(*cell2)
    )
    return [rule], [pos, neg]
