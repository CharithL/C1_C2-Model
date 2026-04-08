"""
Pearl's causal hierarchy rule generator, parameterized by num_cells.

All cell references are FLAT INTEGER indices in [0, num_cells).
No (row, col) tuples. No hardcoded grid size.

5 levels, each with positive + negative confusion test.
"""

import numpy as np
from dataclasses import dataclass
from typing import List
from .environment import CausalRule

COLOR_NAMES = ['black', 'red', 'blue', 'green', 'yellow', 'white']


@dataclass
class ConfusionTest:
    question: str
    test_action: int
    correct_answer: str
    correlational_answer: str
    explanation: str
    target_cells: List[int] = None  # flat cell indices
    test_type: str = "negative"
    rule_id: int = 0
    prev_cell: int = -1

    @property
    def is_confusing(self) -> bool:
        return self.correct_answer != self.correlational_answer


def generate_level(level: int, seed: int = 42, num_cells: int = 8):
    """Generate rules + confusion tests for a level. All cells are ints 0..num_cells-1."""
    rng = np.random.RandomState(seed)
    if level == 1:
        return _level1_common_cause(rng, num_cells)
    elif level == 2:
        return _level2_order_matters(rng, num_cells)
    elif level == 3:
        return _level3_independent_sufficiency(rng, num_cells)
    elif level == 4:
        return _level4_interaction(rng, num_cells)
    elif level == 5:
        return _level5_suppression(rng, num_cells)
    else:
        raise ValueError(f"Unknown level: {level}")


def _sample_cells(rng, num_cells: int, k: int, exclude: list = None) -> list:
    """Sample k distinct flat cell indices, avoiding excluded ones."""
    exclude = set(exclude or [])
    available = [i for i in range(num_cells) if i not in exclude]
    if len(available) < k:
        raise ValueError(f"Not enough cells: need {k}, have {len(available)} after exclusions")
    indices = rng.choice(len(available), size=k, replace=False)
    return [available[i] for i in indices]


def _level1_common_cause(rng, num_cells: int):
    """S -> T1 and S -> T2. Confusion: does T1 cause T2? (No — both are effects of S)"""
    source, t1, t2 = _sample_cells(rng, num_cells, 3)
    c1, c2 = int(rng.randint(1, 6)), int(rng.randint(1, 6))

    rule = CausalRule(
        rule_type="common_cause", level=1,
        conditions={'source': source},
        effects={'color_changes': {t1: c1, t2: c2}},
        description=f"cell {t1} turned {COLOR_NAMES[c1]}, cell {t2} turned {COLOR_NAMES[c2]}",
        tests_causal_confusion="common_cause",
    )

    pos = ConfusionTest(
        question=f"Activate S={source}. Do T1={t1} and T2={t2} change?",
        test_action=source, correct_answer="effect",
        correlational_answer="effect",
        explanation="S is the real cause",
        target_cells=[t1, t2], test_type="positive", rule_id=0,
    )
    neg = ConfusionTest(
        question=f"Activate T1={t1}. Does T2={t2} change?",
        test_action=t1, correct_answer="no_effect",
        correlational_answer="effect",
        explanation="T1 does not cause T2; both are effects of S",
        target_cells=[t2], test_type="negative", rule_id=0,
    )
    return [rule], [pos, neg]


def _level2_order_matters(rng, num_cells: int):
    """A then B -> effect. B then A -> nothing. Confusion: does B alone do anything? (No)"""
    first, second, target = _sample_cells(rng, num_cells, 3)
    color = int(rng.randint(1, 6))

    rule = CausalRule(
        rule_type="ordered_pair", level=2,
        conditions={'first': first, 'second': second},
        effects={'color_changes': {target: color}},
        description=f"cell {target} turned {COLOR_NAMES[color]}",
        tests_causal_confusion="order_matters",
    )

    pos = ConfusionTest(
        question=f"Activate B={second} after A={first}. Does target={target} change?",
        test_action=second, correct_answer="effect",
        correlational_answer="effect",
        explanation="A then B fires the rule",
        target_cells=[target], test_type="positive", rule_id=0,
        prev_cell=first,
    )
    neg = ConfusionTest(
        question=f"Activate B={second} cold. Does target={target} change?",
        test_action=second, correct_answer="no_effect",
        correlational_answer="effect",
        explanation="B alone does nothing; needs A first",
        target_cells=[target], test_type="negative", rule_id=0,
        prev_cell=-1,
    )
    return [rule], [pos, neg]


def _level3_independent_sufficiency(rng, num_cells: int):
    """A -> effect, B -> same effect. Confusion: does a neutral cell cause it? (No)"""
    cause1, cause2, target, neutral = _sample_cells(rng, num_cells, 4)
    color = int(rng.randint(1, 6))

    rule = CausalRule(
        rule_type="confounded_pair", level=3,
        conditions={'cause_1': cause1, 'cause_2': cause2},
        effects={'color_changes': {target: color}},
        description=f"cell {target} turned {COLOR_NAMES[color]}",
        tests_causal_confusion="independent_sufficiency",
    )

    pos = ConfusionTest(
        question=f"Activate A={cause1}. Does target={target} change?",
        test_action=cause1, correct_answer="effect",
        correlational_answer="effect",
        explanation="A alone is sufficient",
        target_cells=[target], test_type="positive", rule_id=0,
    )
    neg = ConfusionTest(
        question=f"Activate neutral={neutral}. Does target={target} change?",
        test_action=neutral, correct_answer="no_effect",
        correlational_answer="effect",
        explanation="Neutral is not a cause",
        target_cells=[target], test_type="negative", rule_id=0,
    )
    return [rule], [pos, neg]


def _level4_interaction(rng, num_cells: int):
    """A then B (or B then A) -> effect. A alone -> nothing. B alone -> nothing."""
    cell1, cell2, target = _sample_cells(rng, num_cells, 3)
    color = int(rng.randint(1, 6))

    rule = CausalRule(
        rule_type="interaction", level=4,
        conditions={'cell_1': cell1, 'cell_2': cell2},
        effects={'color_changes': {target: color}},
        description=f"cell {target} turned {COLOR_NAMES[color]}",
        tests_causal_confusion="interaction",
    )

    pos = ConfusionTest(
        question=f"Activate B={cell2} after A={cell1}. Does target={target} change?",
        test_action=cell2, correct_answer="effect",
        correlational_answer="effect",
        explanation="A then B (or B then A) fires the interaction",
        target_cells=[target], test_type="positive", rule_id=0,
        prev_cell=cell1,
    )
    neg = ConfusionTest(
        question=f"Activate B={cell2} cold. Does target={target} change?",
        test_action=cell2, correct_answer="no_effect",
        correlational_answer="effect",
        explanation="B alone does nothing without A preceding it",
        target_cells=[target], test_type="negative", rule_id=0,
        prev_cell=-1,
    )
    return [rule], [pos, neg]


def _level5_suppression(rng, num_cells: int):
    """A alone -> effect, B alone -> effect, A after B (or B after A) -> suppressed."""
    cell1, cell2, target = _sample_cells(rng, num_cells, 3)
    color = int(rng.randint(1, 6))

    rule = CausalRule(
        rule_type="suppression", level=5,
        conditions={'cell_1': cell1, 'cell_2': cell2},
        effects={'color_changes': {target: color}},
        description=f"cell {target} turned {COLOR_NAMES[color]}",
        tests_causal_confusion="suppression",
    )

    pos = ConfusionTest(
        question=f"Activate A={cell1} cold. Does target={target} change?",
        test_action=cell1, correct_answer="effect",
        correlational_answer="effect",
        explanation="A alone causes the effect",
        target_cells=[target], test_type="positive", rule_id=0,
        prev_cell=-1,
    )
    neg = ConfusionTest(
        question=f"Activate A={cell1} after B={cell2}. Does target={target} change?",
        test_action=cell1, correct_answer="no_effect",
        correlational_answer="effect",
        explanation="A after B is suppressed",
        target_cells=[target], test_type="negative", rule_id=0,
        prev_cell=cell2,
    )
    return [rule], [pos, neg]
