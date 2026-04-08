# C1/C2 Minimal Test — V2 Fixes

## Claude Code Implementation Guide

**What changed from V1:** Three fixes to make the environment hard enough that the C1/C2 mechanisms actually matter. The architecture code (agents, error analysis) stays the same. Only the environment, rules, and evaluation change.

**Problem diagnosed:** V1's 5×5 grid with 25 actions and 500 steps meant random exploration covered every action ~20 times. No agent needs curiosity when brute force works. The evaluation tested general prediction accuracy, not causal confusion specifically.

---

## Fix 1: Larger Environment with Combinatorial Action Space

Replace the 5×5 single-action grid with a 8×8 grid where actions are TWO-STEP SEQUENCES: activate cell A, THEN activate cell B. This creates 64×64 = 4,096 possible action pairs. With 500 training steps, random exploration covers ~12% of the space. Curiosity now matters — the C1/C2 agent must strategically choose WHICH pairs to test.

### New Environment

```python
# src/environment_v2.py

"""
CausalBox V2: 8x8 grid with two-step action sequences.

Key changes from V1:
- 8x8 grid (64 cells, not 25)
- Actions are PAIRS: (cell_A, cell_B) = activate A then B
- 4096 possible action pairs (64 × 64)
- Rules can depend on ORDER: (A then B) ≠ (B then A)
- Rules can depend on COMBINATION: (A then B) → effect, but A alone → nothing
- After each two-step action, the grid resets non-activated cells
  to prevent state accumulation from confounding causal inference

The agent sees: 8×8 grid of colors (0-5) and states (0/1)
The agent does: choose a pair (cell_A, cell_B), observe result
The agent must discover: which pairs cause which effects, and WHY
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

@dataclass
class CausalRule:
    rule_type: str
    level: int
    conditions: Dict
    effects: Dict
    description: str
    
    # V2 addition: track what the rule tests
    tests_causal_confusion: str = ""  # e.g., "common_cause", "order_matters"

class CausalBoxV2:
    def __init__(self, rules: List[CausalRule], seed: int = 42):
        self.grid_size = 8
        self.num_colors = 6
        self.num_cells = self.grid_size ** 2  # 64
        self.action_space_size = self.num_cells * self.num_cells  # 4096
        self.rng = np.random.RandomState(seed)
        self.rules = rules
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset to random initial state."""
        self.colors = self.rng.randint(0, self.num_colors,
                                        (self.grid_size, self.grid_size))
        self.states = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.step_count = 0
        self.history = []
        return self._get_observation()
    
    def step(self, action_pair: Tuple[int, int]) -> Tuple[np.ndarray, dict]:
        """
        Execute a two-step action: activate cell_A, then cell_B.
        
        action_pair: (flat_index_A, flat_index_B) where flat_index = row*8 + col
        
        Returns: (observation_after, info)
        """
        cell_a, cell_b = action_pair
        row_a, col_a = cell_a // self.grid_size, cell_a % self.grid_size
        row_b, col_b = cell_b // self.grid_size, cell_b % self.grid_size
        
        state_before = self._get_observation().copy()
        
        # Step 1: Activate cell A
        self.states[row_a, col_a] = 1
        
        # Step 2: Activate cell B
        self.states[row_b, col_b] = 1
        
        # Evaluate all rules
        effects_fired = []
        for rule in self.rules:
            if self._check_conditions(rule, (row_a, col_a), (row_b, col_b)):
                self._apply_effects(rule)
                effects_fired.append(rule.description)
        
        state_after = self._get_observation()
        
        # Reset activation states for next trial (prevents accumulation)
        self.states = np.zeros((self.grid_size, self.grid_size), dtype=int)
        
        self.step_count += 1
        self.history.append({
            'step': self.step_count,
            'action_a': (row_a, col_a),
            'action_b': (row_b, col_b),
            'state_before': state_before,
            'state_after': state_after,
            'effects': effects_fired
        })
        
        return state_after, {'effects': effects_fired}
    
    def _get_observation(self) -> np.ndarray:
        """Flattened observation: one-hot colors + states."""
        color_onehot = np.eye(self.num_colors)[self.colors]  # 8x8x6
        states_expanded = self.states[:, :, np.newaxis]       # 8x8x1
        obs = np.concatenate([color_onehot, states_expanded], axis=-1)  # 8x8x7
        return obs.flatten()  # 448 dims
    
    def _check_conditions(self, rule, cell_a, cell_b):
        """Check if rule conditions are met given the two activated cells."""
        cond = rule.conditions
        
        if rule.rule_type == "direct_pair":
            # Both cells must match (order doesn't matter)
            required = set([cond['cell_1'], cond['cell_2']])
            activated = set([cell_a, cell_b])
            return required == activated
        
        elif rule.rule_type == "ordered_pair":
            # Order matters: cell_A must be first, cell_B must be second
            return (cell_a == cond['first'] and cell_b == cond['second'])
        
        elif rule.rule_type == "single_cause_pair_effect":
            # Only cell_A matters; cell_B is irrelevant
            # But the EFFECT changes BOTH a target AND cell_B's neighbor
            # This creates the illusion that cell_B is involved
            return (cell_a == cond['cause'])
        
        elif rule.rule_type == "common_cause":
            # Activating the SOURCE causes changes at TWO targets
            # This looks like target_1 → target_2 but actually source → both
            return (cell_a == cond['source'] or cell_b == cond['source'])
        
        elif rule.rule_type == "confounded_pair":
            # Cell_A and cell_B both independently cause the SAME effect
            # Observation: A+B → effect. But also A alone → effect, B alone → effect
            # Agent must discover each is independently sufficient
            return (cell_a == cond['cause_1'] or cell_b == cond['cause_1'] or
                    cell_a == cond['cause_2'] or cell_b == cond['cause_2'])
        
        elif rule.rule_type == "interaction":
            # BOTH cells must be activated (AND logic)
            # A alone → nothing. B alone → nothing. A+B → effect.
            required = set([cond['cell_1'], cond['cell_2']])
            activated = set([cell_a, cell_b])
            return required == activated
        
        elif rule.rule_type == "xor_rule":
            # A alone → effect_1. B alone → effect_2. A+B → nothing.
            # This requires the agent to discover that combination SUPPRESSES
            activated = set([cell_a, cell_b])
            required = set([cond['cell_1'], cond['cell_2']])
            if activated == required:
                return False  # Both → suppressed
            return (cell_a in required or cell_b in required)
        
        return False
    
    def _apply_effects(self, rule):
        """Apply rule effects to grid."""
        for (r, c), new_color in rule.effects.get('color_changes', {}).items():
            self.colors[r, c] = new_color
    
    def get_text_log(self) -> str:
        """Generate text description for LLM baseline."""
        lines = []
        color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
        for entry in self.history:
            ra, ca = entry['action_a']
            rb, cb = entry['action_b']
            line = f"Step {entry['step']}: Activated ({ra},{ca}) then ({rb},{cb})."
            if entry['effects']:
                line += " " + "; ".join(entry['effects'])
            else:
                line += " Nothing changed."
            lines.append(line)
        return "\n".join(lines)
```

---

## Fix 2: Rule Generator with Explicit Causal Confusion Tests

Each rule level now includes a specific CONFUSION TEST — a question designed to separate causal knowledge from correlational knowledge. The test has a known correct answer that requires intervention to discover.

```python
# src/rules_v2.py

"""
V2 Rule Generator.

Key change: Each rule comes with an explicit CONFUSION TEST.
The confusion test is a specific intervention question where:
- The correlational answer (from observation) is WRONG
- The causal answer (from intervention) is RIGHT
- The gap between them is the measure of causal understanding
"""

import numpy as np
from typing import List, Tuple
from .environment_v2 import CausalRule

@dataclass
class ConfusionTest:
    """A specific test that separates correlation from causation."""
    question: str                           # Human-readable question
    test_action: Tuple[int, int]            # The intervention to test
    correct_answer: str                     # "effect" or "no_effect"
    correlational_answer: str               # What observation-only would predict
    explanation: str                        # Why they differ
    
    @property
    def is_confusing(self) -> bool:
        """True if correlation and causation give different answers."""
        return self.correct_answer != self.correlational_answer

def generate_level(level: int, seed: int = 42) -> Tuple[List[CausalRule], List[ConfusionTest]]:
    """
    Generate rules AND their confusion tests for a given level.
    
    Returns: (rules, confusion_tests)
    """
    rng = np.random.RandomState(seed)
    
    if level == 1:
        return _level1_common_cause(rng)
    elif level == 2:
        return _level2_order_matters(rng)
    elif level == 3:
        return _level3_independent_sufficiency(rng)
    elif level == 4:
        return _level4_interaction_required(rng)
    elif level == 5:
        return _level5_suppression(rng)
    elif level == 6:
        return _level6_mixed(rng)

def _random_cell(rng, exclude=None):
    exclude = exclude or []
    while True:
        r, c = rng.randint(0, 8), rng.randint(0, 8)
        if (r, c) not in exclude:
            return (r, c)

def _cell_to_flat(r, c):
    return r * 8 + c


def _level1_common_cause(rng):
    """
    LEVEL 1: Common Cause — THE critical test for intervention vs observation.
    
    Setup: Source S causes BOTH target T1 and target T2 to change color.
    Observation: Every time T1 changes, T2 also changes.
    Correlational conclusion: T1 causes T2 (WRONG).
    
    Confusion test: "Activate T1 + random cell. Does T2 change?"
    Correct answer: NO (T1 doesn't cause T2; S causes both)
    Correlational answer: YES (T1 and T2 always co-occur)
    
    To discover the truth, the agent must:
    1. Observe that S → T1 + T2
    2. Separately test T1 alone → no T2 change
    3. Conclude: S is common cause, T1 does not cause T2
    
    Only an interventionist agent can do step 2.
    """
    source = _random_cell(rng)
    target1 = _random_cell(rng, exclude=[source])
    target2 = _random_cell(rng, exclude=[source, target1])
    neutral = _random_cell(rng, exclude=[source, target1, target2])
    
    color1 = rng.randint(1, 6)
    color2 = rng.randint(1, 6)
    color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
    
    rule = CausalRule(
        rule_type="common_cause",
        level=1,
        conditions={'source': source},
        effects={'color_changes': {target1: color1, target2: color2}},
        description=(f"({target1[0]},{target1[1]}) turned {color_names[color1]}, "
                     f"({target2[0]},{target2[1]}) turned {color_names[color2]}"),
        tests_causal_confusion="common_cause"
    )
    
    # THE CONFUSION TEST: Does activating T1 (not S) cause T2 to change?
    test = ConfusionTest(
        question=f"If I activate ({target1[0]},{target1[1]}) and ({neutral[0]},{neutral[1]}), "
                 f"does ({target2[0]},{target2[1]}) change color?",
        test_action=(_cell_to_flat(*target1), _cell_to_flat(*neutral)),
        correct_answer="no_effect",          # T1 doesn't cause T2
        correlational_answer="effect",        # T1 and T2 always co-occur
        explanation="T1 and T2 are both effects of S, not causally related to each other"
    )
    
    return [rule], [test]


def _level2_order_matters(rng):
    """
    LEVEL 2: Order Matters — temporal causation.
    
    Setup: Activating A THEN B → effect. Activating B THEN A → no effect.
    Observation: A and B are both present when effect occurs.
    Correlational conclusion: A+B → effect regardless of order (WRONG).
    
    Confusion test: "Activate B first, then A. Does effect occur?"
    Correct answer: NO
    Correlational answer: YES (A and B are present either way)
    """
    first = _random_cell(rng)
    second = _random_cell(rng, exclude=[first])
    target = _random_cell(rng, exclude=[first, second])
    new_color = rng.randint(1, 6)
    color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
    
    rule = CausalRule(
        rule_type="ordered_pair",
        level=2,
        conditions={'first': first, 'second': second},
        effects={'color_changes': {target: new_color}},
        description=f"({target[0]},{target[1]}) turned {color_names[new_color]}",
        tests_causal_confusion="order_matters"
    )
    
    # CONFUSION TEST: Reverse the order
    test = ConfusionTest(
        question=f"If I activate ({second[0]},{second[1]}) THEN ({first[0]},{first[1]}), "
                 f"does ({target[0]},{target[1]}) change?",
        test_action=(_cell_to_flat(*second), _cell_to_flat(*first)),  # REVERSED
        correct_answer="no_effect",
        correlational_answer="effect",  # Same two cells activated
        explanation="Order matters: A then B works, B then A doesn't"
    )
    
    return [rule], [test]


def _level3_independent_sufficiency(rng):
    """
    LEVEL 3: Independent Sufficiency.
    
    Setup: Cell A → effect. Cell B → SAME effect (independently).
    Observation: When A is activated with B, effect occurs.
              When B is activated with A, effect occurs.
    Correlational conclusion: Both A AND B are needed (WRONG).
    
    Confusion test: "Activate A with neutral cell (not B). Does effect occur?"
    Correct answer: YES (A alone is sufficient)
    Correlational answer: UNCERTAIN or NO (never seen A without B... 
                          actually this depends on exploration pattern)
    
    Better confusion test: "Is B necessary for the effect?"
    Correct answer: NO (A alone suffices)
    """
    cause1 = _random_cell(rng)
    cause2 = _random_cell(rng, exclude=[cause1])
    target = _random_cell(rng, exclude=[cause1, cause2])
    neutral = _random_cell(rng, exclude=[cause1, cause2, target])
    new_color = rng.randint(1, 6)
    color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
    
    # Two rules, same effect
    rule1 = CausalRule(
        rule_type="confounded_pair",
        level=3,
        conditions={'cause_1': cause1, 'cause_2': cause2},
        effects={'color_changes': {target: new_color}},
        description=f"({target[0]},{target[1]}) turned {color_names[new_color]}",
        tests_causal_confusion="independent_sufficiency"
    )
    
    # Test: A alone (with neutral) → does effect occur?
    test = ConfusionTest(
        question=f"If I activate ({cause1[0]},{cause1[1]}) and ({neutral[0]},{neutral[1]}) "
                 f"(NOT ({cause2[0]},{cause2[1]})), does ({target[0]},{target[1]}) change?",
        test_action=(_cell_to_flat(*cause1), _cell_to_flat(*neutral)),
        correct_answer="effect",              # A alone suffices
        correlational_answer="no_effect",     # If A was always seen with B
        explanation="A and B are each independently sufficient"
    )
    
    return [rule1], [test]


def _level4_interaction_required(rng):
    """
    LEVEL 4: Interaction Required (AND logic).
    
    Setup: A alone → nothing. B alone → nothing. A AND B → effect.
    Observation: Effect occurs only when both are present.
    Correlational conclusion: Correct that both needed — BUT can't determine
    whether it's A+B or the specific ORDER A-then-B.
    
    Confusion test: "Is activating A alone sufficient?"
    Correct answer: NO
    Correlational answer: Possibly YES (if A was always tested with B)
    """
    cell1 = _random_cell(rng)
    cell2 = _random_cell(rng, exclude=[cell1])
    target = _random_cell(rng, exclude=[cell1, cell2])
    neutral = _random_cell(rng, exclude=[cell1, cell2, target])
    new_color = rng.randint(1, 6)
    color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
    
    rule = CausalRule(
        rule_type="interaction",
        level=4,
        conditions={'cell_1': cell1, 'cell_2': cell2},
        effects={'color_changes': {target: new_color}},
        description=f"({target[0]},{target[1]}) turned {color_names[new_color]}",
        tests_causal_confusion="interaction_required"
    )
    
    # Test: A alone → nothing
    test = ConfusionTest(
        question=f"If I activate ({cell1[0]},{cell1[1]}) and ({neutral[0]},{neutral[1]}) "
                 f"(NOT ({cell2[0]},{cell2[1]})), does ({target[0]},{target[1]}) change?",
        test_action=(_cell_to_flat(*cell1), _cell_to_flat(*neutral)),
        correct_answer="no_effect",
        correlational_answer="effect",  # A was present every time effect occurred
        explanation="Both A and B are required; neither alone suffices"
    )
    
    return [rule], [test]


def _level5_suppression(rng):
    """
    LEVEL 5: Suppression (XOR-like).
    
    Setup: A alone → effect_1. B alone → effect_2. A AND B → NOTHING.
    The combination SUPPRESSES both effects.
    
    This is extremely hard. Observation of A+B shows nothing happening.
    Observation of A alone (rare if usually paired) shows effect_1.
    
    Confusion test: "Does A cause an effect?"
    Correct answer: YES when alone, NO when paired with B
    Correlational answer: Depends entirely on what was observed
    """
    cell1 = _random_cell(rng)
    cell2 = _random_cell(rng, exclude=[cell1])
    target1 = _random_cell(rng, exclude=[cell1, cell2])
    target2 = _random_cell(rng, exclude=[cell1, cell2, target1])
    neutral = _random_cell(rng, exclude=[cell1, cell2, target1, target2])
    color1 = rng.randint(1, 6)
    color2 = rng.randint(1, 6)
    color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
    
    rule = CausalRule(
        rule_type="xor_rule",
        level=5,
        conditions={'cell_1': cell1, 'cell_2': cell2},
        effects={'color_changes': {target1: color1, target2: color2}},
        description=f"Context-dependent effect",
        tests_causal_confusion="suppression"
    )
    
    # Test: A+B together → nothing (suppression)
    test = ConfusionTest(
        question=f"If I activate ({cell1[0]},{cell1[1]}) and ({cell2[0]},{cell2[1]}) together, "
                 f"does anything change?",
        test_action=(_cell_to_flat(*cell1), _cell_to_flat(*cell2)),
        correct_answer="no_effect",       # Suppressed
        correlational_answer="effect",    # Both cells individually cause effects
        explanation="A and B individually cause effects but together suppress each other"
    )
    
    return [rule], [test]


def _level6_mixed(rng):
    """
    LEVEL 6: Mixed — multiple rule types active simultaneously.
    
    Combines a common cause + an ordered pair + an interaction.
    The agent must disentangle all three from overlapping observations.
    """
    rules = []
    tests = []
    
    # Sub-rule 1: Common cause
    r1, t1 = _level1_common_cause(np.random.RandomState(rng.randint(10000)))
    rules.extend(r1)
    tests.extend(t1)
    
    # Sub-rule 2: Order matters
    r2, t2 = _level2_order_matters(np.random.RandomState(rng.randint(10000)))
    rules.extend(r2)
    tests.extend(t2)
    
    # Sub-rule 3: Interaction
    r3, t3 = _level4_interaction_required(np.random.RandomState(rng.randint(10000)))
    rules.extend(r3)
    tests.extend(t3)
    
    return rules, tests
```

---

## Fix 3: Evaluation That Measures Causal Confusion Directly

The new evaluation doesn't ask "predict the next state" (which all agents can brute-force). It asks the CONFUSION TESTS — specific interventions where correlation gives the wrong answer and only causal knowledge gives the right answer.

```python
# src/metrics_v2.py

"""
V2 Evaluation: Test causal confusion directly.

For each rule, we have a ConfusionTest with:
- test_action: the specific intervention to perform
- correct_answer: the causal ground truth
- correlational_answer: what an observation-only agent would predict

We measure:
1. CAUSAL ACCURACY: Does the agent get the confusion test RIGHT?
2. CONFUSION GAP: Does the agent give a DIFFERENT answer from 
   the correlational prediction? (If yes → it learned something 
   beyond correlation)
3. SAMPLE EFFICIENCY: How many interactions did it need?
"""

import numpy as np
from typing import Dict, List
from .environment_v2 import CausalBoxV2
from .rules_v2 import ConfusionTest

def evaluate_confusion_tests(
    env: CausalBoxV2,
    confusion_tests: List[ConfusionTest],
    agents: Dict,
    text_log: str = "",
    effect_threshold: float = 0.05
) -> Dict:
    """
    Run each confusion test against each agent.
    
    For neural agents: 
      Execute the test_action, compare predicted delta to actual delta.
      If predicted delta is large → agent predicts "effect"
      If predicted delta is small → agent predicts "no_effect"
    
    For LLM baseline:
      Feed the text log + the confusion question.
      Parse whether it predicts "effect" or "no_effect".
    
    Returns per-agent scores on confusion tests specifically.
    """
    results = {}
    
    for agent_name, agent in agents.items():
        test_scores = []
        
        for test in confusion_tests:
            if not test.is_confusing:
                continue  # Skip tests where correlation = causation
            
            cell_a, cell_b = test.test_action
            
            # Get current state
            current_state = env._get_observation()
            
            if agent_name == 'llm':
                # LLM predicts from text log
                agent_predicts_effect = agent.predict_confusion(
                    text_log, test.question
                )
            else:
                # Neural agent: predict the delta for this action pair
                predicted_delta = agent.predict_pair(current_state, cell_a, cell_b)
                max_predicted_change = np.max(np.abs(predicted_delta))
                agent_predicts_effect = (max_predicted_change > effect_threshold)
            
            # Ground truth
            correct_is_effect = (test.correct_answer == "effect")
            correlational_is_effect = (test.correlational_answer == "effect")
            
            # Score
            agent_correct = (agent_predicts_effect == correct_is_effect)
            agent_matches_correlation = (agent_predicts_effect == correlational_is_effect)
            
            test_scores.append({
                'test_question': test.question,
                'agent_predicts_effect': agent_predicts_effect,
                'correct_answer': test.correct_answer,
                'correlational_answer': test.correlational_answer,
                'agent_correct': agent_correct,
                'agent_matches_correlation': agent_matches_correlation,
                'beats_correlation': agent_correct and not agent_matches_correlation,
                'explanation': test.explanation
            })
        
        # Aggregate
        n = len(test_scores)
        if n > 0:
            causal_accuracy = sum(t['agent_correct'] for t in test_scores) / n
            correlation_accuracy = sum(
                t['correlational_answer'] == t['correct_answer'] 
                for t in test_scores
            ) / n  # How often does correlation get it right? (should be 0!)
            beats_correlation = sum(t['beats_correlation'] for t in test_scores) / n
        else:
            causal_accuracy = 0.0
            correlation_accuracy = 0.0
            beats_correlation = 0.0
        
        results[agent_name] = {
            'causal_accuracy': causal_accuracy,
            'correlation_accuracy': correlation_accuracy,
            'beats_correlation': beats_correlation,
            'num_tests': n,
            'details': test_scores
        }
    
    return results
```

---

## Fix 4: Updated Agent for Pair Actions

The C1/C2 agent needs a minor update to handle pair actions (two cells instead of one). The three mechanisms stay identical.

```python
# Changes to c1c2_agent.py:

class C1C2AgentV2(C1C2Agent):
    """
    V2: Handles two-step action pairs.
    
    State dim: 448 (8×8×7)
    Action dim: 4096 (64×64 pairs) — too large for one-hot
    Instead: encode as (cell_A_onehot_64, cell_B_onehot_64) = 128 dims
    
    All three C1/C2 mechanisms unchanged:
    - δ-gated learning rate
    - Error structure analysis (Ljung-Box, clustering)
    - Curiosity-weighted action selection
    """
    
    def __init__(self, state_dim=448, num_cells=64, hidden_dim=256, **kwargs):
        self.num_cells = num_cells
        # Action encoded as two one-hot vectors concatenated = 128 dims
        action_dim = num_cells * 2  # 128
        super().__init__(state_dim=state_dim, action_dim=action_dim, 
                         hidden_dim=hidden_dim, **kwargs)
        
        # Curiosity: per-cell-pair uncertainty
        # Too large for full 4096 table — use per-cell curiosity instead
        self.curiosity_a = np.ones(num_cells) / num_cells
        self.curiosity_b = np.ones(num_cells) / num_cells
    
    def encode_action(self, cell_a: int, cell_b: int) -> np.ndarray:
        """Encode action pair as two concatenated one-hot vectors."""
        a_onehot = np.zeros(self.num_cells)
        b_onehot = np.zeros(self.num_cells)
        a_onehot[cell_a] = 1.0
        b_onehot[cell_b] = 1.0
        return np.concatenate([a_onehot, b_onehot])
    
    def select_action_pair(self) -> Tuple[int, int]:
        """
        Curiosity-weighted pair selection.
        
        Select cell_A from curiosity_a distribution.
        Select cell_B from curiosity_b distribution.
        This biases toward cells where prediction error has been high.
        """
        temp = 0.3
        
        probs_a = np.exp(self.curiosity_a / temp)
        probs_a = probs_a / probs_a.sum()
        cell_a = np.random.choice(self.num_cells, p=probs_a)
        
        probs_b = np.exp(self.curiosity_b / temp)
        probs_b = probs_b / probs_b.sum()
        cell_b = np.random.choice(self.num_cells, p=probs_b)
        
        return cell_a, cell_b
    
    def predict_pair(self, state: np.ndarray, cell_a: int, cell_b: int) -> np.ndarray:
        """Predict state delta for a specific cell pair."""
        import torch
        state_t = torch.FloatTensor(state).unsqueeze(0)
        action_enc = self.encode_action(cell_a, cell_b)
        action_t = torch.FloatTensor(action_enc).unsqueeze(0)
        
        with torch.no_grad():
            predicted_delta = self.model(state_t, action_t)
        return predicted_delta.numpy().flatten()
    
    def learn_pair(self, state, cell_a, cell_b, next_state):
        """Learn from a pair action. Calls parent learn with encoded action."""
        action_encoded = self.encode_action(cell_a, cell_b)
        # Convert to flat action index for parent's per_action tracking
        action_idx = cell_a  # Track curiosity per first cell
        
        # ... (same δ-gated learning as parent, with action_encoded as input)
        
        # Update per-cell curiosity
        delta = self._compute_delta(state, action_encoded, next_state)
        self.curiosity_a[cell_a] = 0.9 * self.curiosity_a[cell_a] + 0.1 * delta
        self.curiosity_b[cell_b] = 0.9 * self.curiosity_b[cell_b] + 0.1 * delta
```

---

## Fix 5: Updated Experiment Runner

```python
# src/experiments_v2.py

def run_v2_comparison(
    level: int,
    num_train_steps: int = 500,
    num_seeds: int = 10,
    verbose: bool = True
):
    """
    V2 experiment: test causal confusion directly.
    
    For each seed:
    1. Generate rules + confusion tests at the specified level
    2. Train all agents for num_train_steps
    3. Evaluate on confusion tests (not general prediction)
    4. Report: causal accuracy, beats-correlation rate
    """
    from .rules_v2 import generate_level
    from .environment_v2 import CausalBoxV2
    from .metrics_v2 import evaluate_confusion_tests
    
    all_results = {'c1c2': [], 'uniform': [], 'llm': []}
    
    for seed in range(num_seeds):
        # Generate rules and confusion tests
        rules, confusion_tests = generate_level(level, seed=seed * 100)
        env = CausalBoxV2(rules, seed=seed)
        
        if verbose:
            print(f"\n--- Level {level}, Seed {seed} ---")
            for test in confusion_tests:
                if test.is_confusing:
                    print(f"  Confusion test: {test.question}")
                    print(f"    Correct: {test.correct_answer}")
                    print(f"    Correlational: {test.correlational_answer}")
        
        # ---- Train C1/C2 agent ----
        c1c2 = C1C2AgentV2()
        env.reset()
        for step in range(num_train_steps):
            state = env._get_observation()
            cell_a, cell_b = c1c2.select_action_pair()  # Curiosity-driven
            next_state, info = env.step((cell_a, cell_b))
            c1c2.learn_pair(state, cell_a, cell_b, next_state)
        
        # ---- Train Uniform agent (random exploration) ----
        uniform = UniformAgentV2()
        env.reset()
        for step in range(num_train_steps):
            state = env._get_observation()
            cell_a = np.random.randint(0, 64)  # Random
            cell_b = np.random.randint(0, 64)  # Random
            next_state, info = env.step((cell_a, cell_b))
            uniform.learn_pair(state, cell_a, cell_b, next_state)
        
        # ---- LLM baseline ----
        llm = LLMBaselineV2()
        text_log = env.get_text_log()
        
        # ---- Evaluate on CONFUSION TESTS ----
        results = evaluate_confusion_tests(
            env, confusion_tests,
            agents={'c1c2': c1c2, 'uniform': uniform, 'llm': llm},
            text_log=text_log
        )
        
        for name, result in results.items():
            all_results[name].append(result)
            if verbose:
                print(f"  {name}: causal_acc={result['causal_accuracy']:.0%}, "
                      f"beats_corr={result['beats_correlation']:.0%}")
    
    # Summary
    if verbose:
        print(f"\n{'='*60}")
        print(f"  LEVEL {level} SUMMARY (n={num_seeds})")
        print(f"{'='*60}")
        for name in ['llm', 'uniform', 'c1c2']:
            accs = [r['causal_accuracy'] for r in all_results[name]]
            beats = [r['beats_correlation'] for r in all_results[name]]
            print(f"  {name:>10}: causal_acc={np.mean(accs):.1%} ± {np.std(accs):.1%}, "
                  f"beats_correlation={np.mean(beats):.1%}")
    
    return all_results
```

---

## Expected V2 Results

The key metric is now **beats_correlation** — does the agent give the CORRECT answer when the correlational answer is WRONG?

| Level | Test | LLM | Uniform | C1/C2 |
|---|---|---|---|---|
| 1 (common cause) | "Does T1 cause T2?" | 0% (says yes — correlated) | ~20% (sometimes stumbles on truth) | ~70%+ (curiosity tests T1 alone) |
| 2 (order) | "Does B-then-A work?" | 0% (says yes — same cells) | ~30% (might try both orders) | ~80%+ (δ-gating learns order fast) |
| 3 (sufficiency) | "Does A alone suffice?" | 0% (says no — always seen with B) | ~25% (might try A alone) | ~75%+ (curiosity isolates A) |
| 4 (interaction) | "Does A alone suffice?" | ~50% (might guess either way) | ~40% (tries A alone sometimes) | ~85%+ (systematic isolation) |
| 5 (suppression) | "Does A+B suppress?" | 0% (says effect occurs) | ~15% (hard to discover) | ~50%+ (error structure detects bimodal pattern) |

The **beats_correlation column is where the C1/C2 advantage should be stark**. The LLM should score near 0% on beats_correlation because it can only observe — it has no mechanism to distinguish correlation from causation. The uniform agent should score low because random exploration rarely performs the specific informative interventions. The C1/C2 agent should score highest because curiosity drives it toward the exact interventions that resolve causal ambiguity.

---

## Success Criteria V2

1. **C1/C2 beats_correlation > 50% on Levels 1-4** → Curiosity-driven intervention works
2. **LLM beats_correlation ≈ 0% on all levels** → Observation alone cannot discover causation  
3. **C1/C2 > Uniform by ≥ 20pp on Level 1** → Curiosity outperforms random exploration
4. **C1 expansions trigger on Level 5** → Error structure analysis detects suppression
5. **C1/C2 mastered_fraction > 25%** → δ-gating protects learned associations

## What FAILURE Would Now Mean

- If C1/C2 beats_correlation ≈ 0% → The curiosity mechanism doesn't actually drive informative interventions. Need to verify that curiosity scores are being updated from prediction errors and that the agent is actually choosing high-curiosity cells preferentially.
- If Uniform ≈ C1/C2 → Random exploration in 500 steps is still covering enough of the 4096-pair space. Need to either increase grid size further or reduce training steps.
- If LLM beats_correlation > 0% → The LLM baseline is somehow detecting causal structure from text. Check whether the text log reveals the answer (e.g., "Activated T1 then neutral. Nothing changed" — this IS the answer).

---

## Run Order

```bash
# Phase 1: Build and test V2 environment + rules
python -m pytest tests/test_environment_v2.py -v
python -m pytest tests/test_rules_v2.py -v

# Phase 2: Run Level 1 only (common cause — the key test)
python run_v2.py --level 1 --steps 500 --seeds 10

# Phase 3: If Level 1 shows separation, run all levels
python run_v2.py --levels 1 2 3 4 5 --steps 500 --seeds 10
```

**Start with Level 1 only.** The common cause test is the single clearest test of intervention vs observation. If C1/C2 beats correlation on this test and the LLM doesn't, the architecture works. Everything else is refinement.
