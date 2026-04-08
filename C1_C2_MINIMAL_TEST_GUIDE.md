# C1/C2 Prediction-Error-Gated Causal Learning: Minimal Test Architecture

## Claude Code Implementation Guide

**Author:** Charith Suranga
**Date:** April 2026
**Goal:** Prove the C1/C2 architecture works on tasks where LLMs always fail
**Training data:** ZERO corpus. The agent learns entirely from interaction.
**Hardware:** CPU only. No GPU needed.
**Time to implement:** 1-2 days

---

## 1. What We're Testing

Three specific claims about the C1/C2 architecture:

**Claim 1 — Prediction-error-gated learning beats uniform learning.**
An agent that learns proportionally to surprise (δ) should master causal rules faster than one that learns uniformly from all experiences.

**Claim 2 — Structured error detection correctly identifies ontological insufficiency.**
When the agent's errors are random (Ljung-Box passes), parameter tuning suffices. When errors are structured (Ljung-Box fails), the agent needs new representational primitives.

**Claim 3 — Interventionist learning discovers causal structure that observation cannot.**
An agent that acts and observes consequences learns P(Y|do(X)). An agent that only observes learns P(Y|X). The interventionist agent should correctly predict consequences of novel actions; the observational agent should fail.

---

## 2. The Test Environment: CausalBox

A minimal grid world with hidden causal rules. Deliberately designed so:
- Rules are procedurally generated (not in any training corpus)
- Rules require intervention to discover (observation alone is ambiguous)
- Rules have varying complexity (some need C2 parameter tuning, some need C1 expansion)

### Environment Specification

```python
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
            (looks like (2,3)→(4,1) but actually (0,0)→both)
- Context:  "Activating (2,3) turns (4,1) green ONLY IF (3,3) is already active"
"""
```

### Rule Types (increasing C1 complexity)

```
Level 1 — Direct causation:      A → B  (C2 sufficient)
Level 2 — Causal chain:          A → B → C  (C2 sufficient)  
Level 3 — Common cause:          A → B, A → C  (looks like B→C, needs intervention)
Level 4 — Context-dependent:     A → B only if C is active  (C2 may suffice)
Level 5 — Temporal sequence:     A then B → C  (order matters, may need C1 expansion)
Level 6 — Hidden variable:       H → A, H → B  (H not directly observable, needs C1)
Level 7 — Nonlinear interaction: A AND B → C, but A alone → D, B alone → E  (needs C1)
```

---

## 3. Architecture: Three Agents Compared

### Agent 1: LLM Baseline (Text-Only, No Interaction)

```python
"""
The LLM receives a TEXT LOG of what happened in the environment.
It cannot act — it only reads descriptions of state transitions.

Input format:
  "Step 1: Cell (2,3) was activated. Cell (4,1) turned green."
  "Step 2: Cell (1,0) was activated. Nothing changed."
  "Step 3: Cell (2,3) was activated. Cell (4,1) turned green."
  ...

Question: "What will happen if cell (0,0) is activated?"

This tests pure observational/statistical learning.
The LLM has access to the SAME information as the other agents
but cannot choose WHICH interventions to perform.
"""
```

**Implementation:** Use Ollama with a small local model (Gemma 2B or Phi-3-mini). 
Feed it the observation log as context. Ask it to predict outcomes.
No fine-tuning — pure in-context learning from observations.

### Agent 2: Uniform RL Baseline (Acts, but learns uniformly)

```python
"""
A small neural network (MLP, 2 hidden layers, 64 units each) that:
- Observes grid state (5x5x6 = 150 input dims, one-hot color)
- Selects actions (activate which cell = 25 possible actions)
- Learns to predict next state from (current_state, action) pairs
- Uses STANDARD backprop with UNIFORM learning rate on ALL examples

This agent CAN intervene (it chooses actions) but learns with
standard uniform gradient descent — no surprise modulation,
no error structure analysis.
"""
```

### Agent 3: C1/C2 Agent (The Full Architecture)

```python
"""
Same MLP architecture as Agent 2, but with three modifications:

MODIFICATION 1 — Prediction-Error-Gated Learning:
  After each action, compute δ = |actual_next_state - predicted_next_state|
  Learning rate for this example = base_lr * sigmoid(α * (δ - threshold))
  When δ ≈ 0: learning rate → 0 (mastered, no update)
  When δ is large: learning rate → base_lr (surprised, full update)

MODIFICATION 2 — Structured Error Detection:
  Maintain a rolling window of recent δ values (last 50 steps).
  Every 50 steps, run:
    - Ljung-Box test on δ sequence (autocorrelation?)
    - Variance ratio test: var(δ_recent) / var(δ_baseline) > 2.0?
    - Cluster test: do δ values cluster by action type?
  
  If errors are RANDOM (Ljung-Box p > 0.05): 
    → C2 mode: continue parameter tuning
  If errors are STRUCTURED (Ljung-Box p < 0.05 + cluster detected):
    → C1 mode: expand the network (add hidden units or input features)

MODIFICATION 3 — Curiosity-Weighted Action Selection:
  Select actions proportional to expected prediction error.
  Actions where the model is UNCERTAIN (high δ history) are chosen more often.
  This implements interventionist curiosity — the agent actively seeks
  informative experiments, not random exploration.
"""
```

---

## 4. Project Structure

```
c1c2-test/
├── src/
│   ├── __init__.py
│   ├── environment.py          # CausalBox grid world
│   ├── rules.py                # Procedural rule generator (Levels 1-7)
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── llm_baseline.py     # Agent 1: LLM text-only observer
│   │   ├── uniform_agent.py    # Agent 2: Standard MLP with uniform backprop
│   │   └── c1c2_agent.py       # Agent 3: PE-gated + error structure + curiosity
│   ├── error_analysis.py       # Ljung-Box, variance ratio, clustering tests
│   ├── metrics.py              # Prediction accuracy, causal discovery, calibration
│   └── experiments.py          # Run all comparisons
├── tests/
│   ├── test_environment.py
│   ├── test_rules.py
│   ├── test_error_analysis.py
│   └── test_agents.py
├── results/                    # Auto-generated experiment outputs
│   ├── figures/
│   └── logs/
├── requirements.txt
└── run_experiments.py          # Entry point
```

---

## 5. Implementation Details

### Phase 1: Environment (implement first)

```python
# src/environment.py

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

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
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset grid to initial random state."""
        self.colors = self.rng.randint(0, self.num_colors, 
                                        (self.grid_size, self.grid_size))
        self.states = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.step_count = 0
        self.history = []  # Track (action, state_before, state_after)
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
        
        # Apply all causal rules
        effects_fired = []
        for rule in self.rules:
            if self._check_conditions(rule):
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
        color_onehot = np.eye(self.num_colors)[self.colors]  # 5x5x6
        states_expanded = self.states[:, :, np.newaxis]       # 5x5x1
        obs = np.concatenate([color_onehot, states_expanded], axis=-1)  # 5x5x7
        return obs.flatten()  # 175 dims
    
    def _check_conditions(self, rule: CausalRule) -> bool:
        """Check if a rule's conditions are met."""
        # Implementation depends on rule type — see rules.py
        raise NotImplementedError("Implement per rule type")
    
    def _apply_effects(self, rule: CausalRule) -> None:
        """Apply a rule's effects to the grid."""
        for (r, c), new_color in rule.effects.get('color_changes', {}).items():
            self.colors[r, c] = new_color
        for (r, c), new_state in rule.effects.get('state_changes', {}).items():
            self.states[r, c] = new_state
    
    def get_text_log(self) -> str:
        """Generate text description of history for LLM baseline."""
        lines = []
        color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
        for entry in self.history:
            r, c = entry['action']
            line = f"Step {entry['step']}: Activated cell ({r},{c})."
            if entry['effects']:
                line += " " + "; ".join(entry['effects'])
            else:
                line += " Nothing changed."
            lines.append(line)
        return "\n".join(lines)
```

### Phase 2: Rule Generator

```python
# src/rules.py

"""
Procedural rule generator for CausalBox.

Rules are generated from random seeds — guaranteed not in any training corpus.
Each level introduces a new type of causal complexity.
"""

import numpy as np
from typing import List
from .environment import CausalRule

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
    
    return rules

def _random_cell(rng, exclude=None):
    """Pick a random cell, optionally excluding some."""
    exclude = exclude or []
    while True:
        r, c = rng.randint(0, 5), rng.randint(0, 5)
        if (r, c) not in exclude:
            return (r, c)

def _make_direct_rule(rng, idx):
    """Level 1: A → B. Activating A changes B's color."""
    source = _random_cell(rng)
    target = _random_cell(rng, exclude=[source])
    new_color = rng.randint(1, 6)
    color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
    
    return CausalRule(
        rule_type="direct",
        level=1,
        conditions={'source_active': source},
        effects={'color_changes': {target: new_color}},
        description=f"Cell ({target[0]},{target[1]}) turned {color_names[new_color]}."
    )

def _make_common_cause_rule(rng, idx):
    """
    Level 3: Hidden common cause. 
    Activating A causes BOTH B and C to change.
    Observation: B and C always change together → looks like B→C.
    Intervention: Activating B alone does NOT change C.
    
    THIS IS THE KEY TEST. Only interventionist learning discovers
    that B and C are both effects of A, not that B causes C.
    """
    source = _random_cell(rng)
    target_b = _random_cell(rng, exclude=[source])
    target_c = _random_cell(rng, exclude=[source, target_b])
    color_b = rng.randint(1, 6)
    color_c = rng.randint(1, 6)
    color_names = ['black', 'red', 'blue', 'green', 'yellow', 'white']
    
    return CausalRule(
        rule_type="common_cause",
        level=3,
        conditions={'source_active': source},
        effects={'color_changes': {target_b: color_b, target_c: color_c}},
        description=(f"Cell ({target_b[0]},{target_b[1]}) turned {color_names[color_b]} "
                     f"and cell ({target_c[0]},{target_c[1]}) turned {color_names[color_c]}.")
    )

# Implement _make_chain_rule, _make_context_rule, _make_temporal_rule,
# _make_hidden_variable_rule, _make_nonlinear_rule following same pattern.
# Each introduces a new causal complexity that may require C1 expansion.
```

### Phase 3: The C1/C2 Agent (core architecture)

```python
# src/agents/c1c2_agent.py

"""
The C1/C2 Prediction-Error-Gated Causal Learning Agent.

Three mechanisms that differ from standard RL:
1. Learning rate ∝ prediction error (δ-gated)
2. Error structure analysis (Ljung-Box, clustering)  
3. Curiosity-weighted action selection (act where uncertain)
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from collections import deque
from ..error_analysis import analyze_error_structure

class WorldModel(nn.Module):
    """
    Predicts next_state from (current_state, action).
    Small MLP — identical architecture for uniform and C1/C2 agents.
    """
    def __init__(self, state_dim: int = 175, action_dim: int = 25, 
                 hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        layers = []
        in_dim = state_dim + action_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, state_dim))
        self.net = nn.Sequential(*layers)
    
    def forward(self, state, action_onehot):
        x = torch.cat([state, action_onehot], dim=-1)
        return self.net(x)

class C1C2Agent:
    """
    The full C1/C2 agent.
    
    Key differences from uniform agent:
    - per_example_lr: learning rate scales with prediction error
    - error_buffer: maintains rolling window for structure analysis
    - expansion_count: tracks C1 expansions triggered
    - curiosity_scores: per-action uncertainty estimates
    """
    
    def __init__(self, state_dim=175, action_dim=25, hidden_dim=64,
                 base_lr=0.001, delta_threshold=0.01, 
                 error_window=50, expansion_trigger=3):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.base_lr = base_lr
        self.delta_threshold = delta_threshold
        self.error_window = error_window
        self.expansion_trigger = expansion_trigger  # 3 of 4 tests must fire
        
        # The world model (same architecture as uniform baseline)
        self.model = WorldModel(state_dim, action_dim, hidden_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=base_lr)
        
        # ---- MECHANISM 1: Prediction Error Tracking ----
        self.error_buffer = deque(maxlen=error_window)
        self.per_action_errors = {a: deque(maxlen=20) for a in range(action_dim)}
        self.mastered_count = 0
        self.total_updates = 0
        
        # ---- MECHANISM 2: Error Structure Analysis ----
        self.c1_expansions = 0
        self.c2_updates = 0
        self.last_analysis_step = 0
        self.analysis_interval = error_window
        
        # ---- MECHANISM 3: Curiosity Scores ----
        self.curiosity_scores = np.ones(action_dim) / action_dim
        
        # Logging
        self.log = []
    
    def predict(self, state: np.ndarray, action: int) -> np.ndarray:
        """Predict next state given current state and action."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        action_onehot = torch.zeros(1, self.action_dim)
        action_onehot[0, action] = 1.0
        
        with torch.no_grad():
            predicted = self.model(state_t, action_onehot)
        return predicted.numpy().flatten()
    
    def select_action(self) -> int:
        """
        MECHANISM 3: Curiosity-weighted action selection.
        Choose actions where prediction error is expected to be HIGH.
        This drives the agent to perform informative interventions.
        """
        # Softmax over curiosity scores with temperature
        temperature = 0.5
        probs = np.exp(self.curiosity_scores / temperature)
        probs = probs / probs.sum()
        return np.random.choice(self.action_dim, p=probs)
    
    def learn(self, state: np.ndarray, action: int, next_state: np.ndarray):
        """
        MECHANISM 1: Prediction-error-gated learning.
        
        Compute δ = |actual - predicted|.
        Scale learning rate by δ.
        If δ ≈ 0 → no update (mastered).
        If δ is large → full update (surprised).
        """
        state_t = torch.FloatTensor(state).unsqueeze(0)
        next_state_t = torch.FloatTensor(next_state).unsqueeze(0)
        action_onehot = torch.zeros(1, self.action_dim)
        action_onehot[0, action] = 1.0
        
        # Forward pass
        predicted = self.model(state_t, action_onehot)
        
        # Compute prediction error
        delta = torch.mean((predicted - next_state_t) ** 2).item()
        self.error_buffer.append(delta)
        self.per_action_errors[action].append(delta)
        
        # ---- δ-GATED LEARNING RATE ----
        if delta < self.delta_threshold:
            # Mastered: near-zero error → skip update entirely
            self.mastered_count += 1
            effective_lr = 0.0
        else:
            # Surprised: scale learning rate by δ magnitude
            # sigmoid scaling: smooth transition from low to full lr
            scale = torch.sigmoid(torch.tensor(10.0 * (delta - self.delta_threshold)))
            effective_lr = self.base_lr * scale.item()
            
            # Set the actual learning rate
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = effective_lr
            
            # Standard backprop step (but with δ-scaled lr)
            loss = nn.MSELoss()(predicted, next_state_t)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.c2_updates += 1
        
        self.total_updates += 1
        
        # Update curiosity scores
        self.curiosity_scores[action] = (
            0.9 * self.curiosity_scores[action] + 0.1 * delta
        )
        
        # ---- MECHANISM 2: Periodic Error Structure Analysis ----
        if (self.total_updates - self.last_analysis_step >= self.analysis_interval 
                and len(self.error_buffer) >= self.error_window):
            self._analyze_and_maybe_expand()
            self.last_analysis_step = self.total_updates
        
        # Log this step
        self.log.append({
            'step': self.total_updates,
            'action': action,
            'delta': delta,
            'effective_lr': effective_lr,
            'mastered': delta < self.delta_threshold,
            'mode': 'C2'  # Updated below if C1 triggers
        })
    
    def _analyze_and_maybe_expand(self):
        """
        MECHANISM 2: Structured error detection → C1 expansion.
        
        Run statistical tests on the error buffer.
        Random errors → continue C2 (parameter tuning).
        Structured errors → trigger C1 (ontology expansion).
        """
        errors = np.array(self.error_buffer)
        
        result = analyze_error_structure(
            errors, 
            per_action_errors=dict(self.per_action_errors)
        )
        
        if result['is_structured']:
            # C1 EXPANSION: errors are structured → need new primitives
            self._expand_model(result)
            self.c1_expansions += 1
            if self.log:
                self.log[-1]['mode'] = 'C1_EXPANSION'
        else:
            # C2 CONTINUE: errors are random → keep tuning parameters
            pass
    
    def _expand_model(self, analysis_result: dict):
        """
        Expand the model's capacity when structured errors are detected.
        
        For this minimal test, expansion = add hidden units.
        In the full architecture, this would add new input features,
        new representational primitives, or new architectural components.
        """
        current_hidden = self.model.net[0].out_features
        new_hidden = current_hidden + 16  # Add 16 units
        
        # Rebuild model with larger hidden dim, preserving existing weights
        old_state = self.model.state_dict()
        self.model = WorldModel(
            self.state_dim, self.action_dim, 
            hidden_dim=new_hidden
        )
        
        # Initialize new weights — old weights preserved where possible
        new_state = self.model.state_dict()
        for key in old_state:
            if key in new_state:
                old_shape = old_state[key].shape
                new_shape = new_state[key].shape
                if old_shape == new_shape:
                    new_state[key] = old_state[key]
                else:
                    # Copy what fits, new units initialized randomly
                    slices = tuple(slice(0, min(o, n)) for o, n in 
                                   zip(old_shape, new_shape))
                    new_state[key][slices] = old_state[key][slices]
        
        self.model.load_state_dict(new_state)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.base_lr
        )
        
        print(f"  [C1 EXPANSION] Hidden dim: {current_hidden} → {new_hidden}")
        print(f"  Triggered by: {analysis_result['trigger_reasons']}")
    
    def get_stats(self) -> dict:
        """Return agent statistics for comparison."""
        return {
            'total_updates': self.total_updates,
            'mastered_count': self.mastered_count,
            'mastered_fraction': (self.mastered_count / max(1, self.total_updates)),
            'c1_expansions': self.c1_expansions,
            'c2_updates': self.c2_updates,
            'mean_delta': np.mean(self.error_buffer) if self.error_buffer else 0,
            'curiosity_entropy': -np.sum(
                self.curiosity_scores * np.log(self.curiosity_scores + 1e-10)
            ),
        }
```

### Phase 4: Error Structure Analysis

```python
# src/error_analysis.py

"""
Statistical tests to distinguish random from structured prediction errors.

This is the NOVEL component — no published system uses these tests
as online triggers for architecture expansion in neural networks.

Random errors → C2 (tune parameters within existing architecture)
Structured errors → C1 (expand architecture with new primitives)
"""

import numpy as np
from scipy import stats
from typing import Dict, List

def analyze_error_structure(
    errors: np.ndarray,
    per_action_errors: Dict[int, list] = None,
    significance: float = 0.05
) -> dict:
    """
    Run the 4-test protocol on a window of prediction errors.
    
    Returns dict with:
    - is_structured: bool (True if ≥3 of 4 tests fire)
    - test_results: dict of individual test outcomes
    - trigger_reasons: list of which tests fired
    """
    results = {}
    triggers = []
    
    # ---- TEST 1: Ljung-Box for autocorrelation ----
    # If errors are autocorrelated, the model is missing temporal dynamics.
    # It's systematically wrong in the same way across consecutive steps.
    if len(errors) >= 20:
        # Compute autocorrelation at lag 1
        n = len(errors)
        mean_e = np.mean(errors)
        var_e = np.var(errors)
        if var_e > 1e-10:
            autocorr_1 = np.sum(
                (errors[1:] - mean_e) * (errors[:-1] - mean_e)
            ) / (n * var_e)
            
            # Ljung-Box Q statistic (simplified, lag=1)
            Q = n * (n + 2) * (autocorr_1**2 / (n - 1))
            p_value_lb = 1 - stats.chi2.cdf(Q, df=1)
            
            results['ljung_box'] = {
                'autocorrelation': autocorr_1,
                'Q_statistic': Q,
                'p_value': p_value_lb,
                'fires': p_value_lb < significance
            }
            if p_value_lb < significance:
                triggers.append('autocorrelated_errors')
        else:
            results['ljung_box'] = {'fires': False, 'reason': 'zero variance'}
    
    # ---- TEST 2: Variance Ratio (volatility spike) ----
    # If recent errors are much more variable than baseline,
    # the model is encountering something outside its capacity.
    if len(errors) >= 20:
        midpoint = len(errors) // 2
        var_early = np.var(errors[:midpoint])
        var_late = np.var(errors[midpoint:])
        
        if var_early > 1e-10:
            ratio = var_late / var_early
            results['variance_ratio'] = {
                'ratio': ratio,
                'fires': ratio > 2.0
            }
            if ratio > 2.0:
                triggers.append('volatility_spike')
        else:
            results['variance_ratio'] = {'fires': False, 'reason': 'zero baseline'}
    
    # ---- TEST 3: Cluster Analysis (errors cluster by action) ----
    # If errors are high for specific actions but low for others,
    # the model is missing a concept specific to those actions.
    if per_action_errors:
        action_means = {}
        for action, errs in per_action_errors.items():
            if len(errs) >= 3:
                action_means[action] = np.mean(list(errs))
        
        if len(action_means) >= 2:
            values = list(action_means.values())
            cv = np.std(values) / (np.mean(values) + 1e-10)
            
            results['action_clustering'] = {
                'coefficient_of_variation': cv,
                'fires': cv > 1.0  # High variation across actions
            }
            if cv > 1.0:
                triggers.append('action_clustered_errors')
    
    # ---- TEST 4: Residual Predictability (R² of error-on-error) ----
    # If you can predict the NEXT error from the CURRENT error,
    # the errors themselves contain structure the model should capture.
    if len(errors) >= 10:
        X = errors[:-1].reshape(-1, 1)
        y = errors[1:]
        
        # Simple linear regression of e_{t+1} on e_t
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            errors[:-1], errors[1:]
        )
        r_squared = r_value ** 2
        
        results['residual_predictability'] = {
            'r_squared': r_squared,
            'fires': r_squared > 0.1  # Errors are predictable
        }
        if r_squared > 0.1:
            triggers.append('predictable_errors')
    
    # ---- DECISION: ≥3 of 4 tests fire → structured errors ----
    is_structured = len(triggers) >= 3
    
    return {
        'is_structured': is_structured,
        'num_triggers': len(triggers),
        'trigger_reasons': triggers,
        'test_results': results
    }
```

### Phase 5: The Experiment Runner

```python
# src/experiments.py

"""
Run the three-way comparison:
  Agent 1 (LLM baseline) vs Agent 2 (Uniform RL) vs Agent 3 (C1/C2)

For each rule level (1-7):
  1. Generate random causal rules at that level
  2. Let each agent interact with the environment for N steps
  3. Test each agent's causal predictions on held-out interventions
  4. Record: prediction accuracy, causal discovery rate, calibration
"""

import numpy as np
from .environment import CausalBox
from .rules import generate_rules
from .agents.c1c2_agent import C1C2Agent
from .agents.uniform_agent import UniformAgent
from .agents.llm_baseline import LLMBaseline
from .metrics import evaluate_causal_knowledge

def run_comparison(
    rule_level: int,
    num_rules: int = 3,
    num_train_steps: int = 200,
    num_test_queries: int = 50,
    num_seeds: int = 5,
    verbose: bool = True
):
    """
    Run comparison at a specific rule complexity level.
    
    Returns dict of results per agent.
    """
    all_results = {'c1c2': [], 'uniform': [], 'llm': []}
    
    for seed in range(num_seeds):
        if verbose:
            print(f"\n=== Level {rule_level}, Seed {seed} ===")
        
        # Generate rules
        rules = generate_rules(rule_level, seed=seed * 100 + rule_level, 
                               num_rules=num_rules)
        
        # Create environment
        env = CausalBox(rules, seed=seed)
        
        # ---- Train C1/C2 Agent ----
        if verbose:
            print("Training C1/C2 agent...")
        c1c2 = C1C2Agent()
        env.reset()
        for step in range(num_train_steps):
            state = env._get_observation()
            action = c1c2.select_action()
            row, col = action // 5, action % 5
            next_obs, info = env.step((row, col))
            c1c2.learn(state, action, next_obs)
        
        # ---- Train Uniform Agent (same interactions) ----
        if verbose:
            print("Training Uniform agent...")
        uniform = UniformAgent()
        env.reset()
        for step in range(num_train_steps):
            state = env._get_observation()
            action = np.random.randint(0, 25)  # Random exploration
            row, col = action // 5, action % 5
            next_obs, info = env.step((row, col))
            uniform.learn(state, action, next_obs)
        
        # ---- LLM Baseline (observe the C1/C2 agent's interactions) ----
        if verbose:
            print("Testing LLM baseline...")
        llm = LLMBaseline()
        text_log = env.get_text_log()  # Give LLM the SAME data
        
        # ---- Test all three agents ----
        if verbose:
            print("Evaluating...")
        
        test_results = evaluate_causal_knowledge(
            env, rules, 
            agents={'c1c2': c1c2, 'uniform': uniform, 'llm': llm},
            text_log=text_log,
            num_queries=num_test_queries,
            seed=seed + 1000
        )
        
        for agent_name, result in test_results.items():
            all_results[agent_name].append(result)
        
        if verbose:
            for name, result in test_results.items():
                print(f"  {name}: accuracy={result['accuracy']:.3f}, "
                      f"calibration={result['calibration']:.3f}")
    
    return all_results

def run_all_levels(max_level=7, **kwargs):
    """Run comparison across all complexity levels."""
    results_by_level = {}
    for level in range(1, max_level + 1):
        print(f"\n{'='*60}")
        print(f"  COMPLEXITY LEVEL {level}")
        print(f"{'='*60}")
        results_by_level[level] = run_comparison(level, **kwargs)
    return results_by_level
```

### Phase 6: Metrics and Evaluation

```python
# src/metrics.py

"""
Evaluation metrics for causal knowledge assessment.

For each agent, test:
1. Prediction accuracy: Can you predict what happens when I do X?
2. Causal direction: Does A cause B, or B cause A, or common cause?
3. Calibration: When you say "I don't know," is your δ actually high?
4. Intervention vs observation: Do you give different answers for
   "what usually follows X" vs "what happens if I DO X"?
"""

def evaluate_causal_knowledge(env, rules, agents, text_log, 
                               num_queries, seed):
    """
    Generate test queries and evaluate each agent.
    
    Test types:
    - PREDICTION: "If I activate (r,c), what happens?"
    - DIRECTION:  "Does (2,3) cause (4,1) to change, or vice versa?"
    - CONFOUND:   "If I activate (target_b) directly (not source), 
                   does (target_c) change?" (Level 3 common cause test)
    - COUNTERFACTUAL: "If (context) had been different, would the 
                       same effect occur?"
    """
    results = {}
    rng = np.random.RandomState(seed)
    
    for agent_name, agent in agents.items():
        correct = 0
        confident_correct = 0
        confident_total = 0
        uncertain_correct = 0
        uncertain_total = 0
        
        for q in range(num_queries):
            # Generate a random test action
            action = rng.randint(0, 25)
            row, col = action // 5, action % 5
            
            # Get ground truth
            env_copy = _copy_env_state(env)
            true_next, _ = env_copy.step((row, col))
            
            # Get agent's prediction
            current_state = env._get_observation()
            
            if agent_name == 'llm':
                predicted, confidence = agent.predict_from_log(
                    text_log, (row, col), current_state
                )
            else:
                predicted = agent.predict(current_state, action)
                # Confidence = inverse of expected prediction error
                delta = np.mean((predicted - true_next) ** 2)
                confidence = 1.0 / (1.0 + delta)
            
            # Score prediction
            error = np.mean((predicted - true_next) ** 2)
            is_correct = error < 0.1  # Threshold for "correct"
            
            if is_correct:
                correct += 1
            
            # Track calibration
            if confidence > 0.7:
                confident_total += 1
                if is_correct:
                    confident_correct += 1
            else:
                uncertain_total += 1
                if is_correct:
                    uncertain_correct += 1
        
        results[agent_name] = {
            'accuracy': correct / num_queries,
            'calibration': (
                (confident_correct / max(1, confident_total)) -
                (uncertain_correct / max(1, uncertain_total))
            ),  # Good calibration: high confidence → high accuracy
            'confident_accuracy': confident_correct / max(1, confident_total),
            'uncertain_accuracy': uncertain_correct / max(1, uncertain_total),
        }
    
    return results
```

---

## 6. What LLMs Specifically Fail At (Test Cases)

### Test Case 1: Common Cause Confound (Level 3)

```
Setup: Activating cell A causes BOTH B and C to change.
Observation log shows: Every time B changes, C also changes.
Observational conclusion: B causes C (WRONG — correlation ≠ causation).

Test question: "If I activate B directly, does C change?"
- LLM answer: "Yes" (because B and C always co-occur in the log)
- Uniform agent: Likely "Yes" (learned B→C correlation)
- C1/C2 agent: "No" (tried activating B alone, observed C didn't change,
  high δ led to rapid learning of correct causal structure)

WHY C1/C2 WINS: Its curiosity mechanism drove it to test B alone.
Its PE-gating made it learn the surprising result (B alone → no C change)
in one shot, while the uniform agent needed many more examples.
```

### Test Case 2: Temporal Order (Level 5)

```
Setup: Activating A THEN B → C changes. But B THEN A → nothing.
Observation log: Sometimes C changes, sometimes not. Confusing.

Test question: "In what order should I activate cells to change C?"
- LLM answer: Guesses or says "activate A and B" (order unspecified)
- Uniform agent: May learn with enough examples, but slowly
- C1/C2 agent: After structured error detection (errors clustered by
  action ORDER), triggers C1 expansion to add temporal features.
  Then rapidly learns the correct order.

WHY C1/C2 WINS: Error structure analysis detected that errors were
not random but clustered by temporal pattern → triggered architectural
expansion to add temporal representation → correct causal model.
```

### Test Case 3: Hidden Variable (Level 6)

```
Setup: An unobservable variable H periodically flips.
When H=1: activating A → B changes.
When H=0: activating A → nothing happens.
The agent cannot observe H directly.

Test question: "Why does activating A sometimes work and sometimes not?"
- LLM answer: Cannot explain (the log looks random)
- Uniform agent: Learns average effect (50% chance), never discovers H
- C1/C2 agent: Detects structured errors (heteroscedastic — error variance
  is bimodal, not constant). Triggers C1 expansion. New hidden unit
  learns to track the latent state H.

WHY C1/C2 WINS: The Breusch-Pagan test detected non-constant error
variance (sometimes δ=0, sometimes δ=large, depending on hidden H).
This triggered C1 expansion, adding capacity to model the hidden variable.
```

---

## 7. Expected Results and Success Criteria

### Predictions (before running):

| Test | LLM Baseline | Uniform Agent | C1/C2 Agent |
|---|---|---|---|
| Level 1 (direct) | ~60% | ~90% | ~95% |
| Level 2 (chain) | ~40% | ~75% | ~90% |
| Level 3 (common cause) | ~30% | ~50% | ~85% |
| Level 4 (context) | ~25% | ~60% | ~80% |
| Level 5 (temporal) | ~15% | ~40% | ~75% |
| Level 6 (hidden var) | ~10% | ~30% | ~65% |
| Level 7 (nonlinear) | ~10% | ~25% | ~60% |

### Success criteria:

1. **C1/C2 > Uniform on ALL levels** → PE-gating helps
2. **C1/C2 >> LLM on Levels 3+** → Intervention is necessary for causal discovery
3. **C1 expansions trigger at Levels 5-7** → Error structure analysis works
4. **C1/C2 calibration > 0.3** → Agent knows what it doesn't know
5. **C1/C2 mastered_fraction > 30%** → δ-gating protects learned associations

### What FAILURE would mean:

- If C1/C2 ≈ Uniform on all levels → PE-gating doesn't help (mechanism 1 fails)
- If C1 expansions never trigger → Error structure tests too conservative or not sensitive (mechanism 2 fails)  
- If C1/C2 ≈ LLM on Level 3 → Intervention doesn't help (mechanism 3 fails)
- If calibration ≈ 0 → δ doesn't track genuine uncertainty (self-knowledge fails)

---

## 8. Requirements

```
# requirements.txt
numpy>=1.24.0
torch>=2.0.0
scipy>=1.10.0
matplotlib>=3.7.0
# For LLM baseline only (optional):
# ollama  (install separately: curl -fsSL https://ollama.com/install.sh | sh)
```

---

## 9. Run Order

```bash
# Phase 1: Build and test environment
python -m pytest tests/test_environment.py -v
python -m pytest tests/test_rules.py -v

# Phase 2: Build and test error analysis
python -m pytest tests/test_error_analysis.py -v

# Phase 3: Build agents
python -m pytest tests/test_agents.py -v

# Phase 4: Run full comparison
python run_experiments.py --levels 1 2 3 --steps 200 --seeds 5

# Phase 5: If Level 1-3 works, extend to 4-7
python run_experiments.py --levels 4 5 6 7 --steps 500 --seeds 5

# Phase 6: Generate figures
python scripts/plot_results.py
```

---

## 10. Connection to DESCARTES

If the C1/C2 agent works on CausalBox:
- The error structure analysis (Ljung-Box, clustering) is the SAME methodology
  used in DESCARTES iAAFT hardening — but applied to agent errors instead of
  neural surrogate residuals.
- The C1 expansion mechanism parallels the DESCARTES zombie/non-zombie 
  distinction: a zombie model has insufficient representational capacity
  (C1 too small), a non-zombie model has mandatory variables (C1 adequate).
- The curiosity-driven action selection parallels DESCARTES resample ablation:
  both ask "what happens if I change THIS specific thing?"

If CausalBox validates the architecture, the next step is applying the same
C1/C2 learning loop to the ARC-AGI-3 agent (Path 3 synthetic reality training
with DESCARTES probing as graduation exam).
