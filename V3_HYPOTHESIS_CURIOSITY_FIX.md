# V3 Fix: Hypothesis-Discriminating Curiosity

## For Claude Code — apply to existing c1c2-test project

## Problem

C1/C2 agent scores 0% on causal confusion test. It "masters" correlations (98% mastered) 
then locks them in via δ-gating. The curiosity mechanism (go where δ is high) never drives 
the agent to test T1 alone because nothing happens there — δ is low. But that's exactly 
the experiment needed to discover that T1 doesn't cause T2.

## Fix: Replace prediction-error curiosity with hypothesis-disagreement curiosity

### What to change in `src/agents_v2/c1c2_agent_v2.py`:

**1. Add a simple causal hypothesis tracker:**

```python
class CausalHypothesisTracker:
    """
    Maintains two competing hypotheses for every observed co-occurrence:
    H1 (common cause): When A and B always change together, a hidden 
        common cause C triggers both. Prediction: A alone → no B change.
    H2 (causal chain): A causes B (or B causes A).
        Prediction: A alone → B changes.
    
    Tracks which cell-pairs always co-occur in effects, then generates 
    "disambiguation experiments" — actions that test one without the other.
    """
    
    def __init__(self, num_cells=64):
        self.num_cells = num_cells
        # Track which cells change together
        # co_occurrence[i][j] = count of times cell i and cell j both changed in same step
        self.co_occurrence = np.zeros((num_cells, num_cells))
        # Track which cells were ACTIVATED (not just changed)
        # activation_effects[cell] = list of cells that changed when this cell was activated
        self.activation_effects = {i: [] for i in range(num_cells)}
        # Disambiguation experiments needed
        self.pending_experiments = []  # list of (cell_to_test, cell_to_check)
    
    def observe(self, cell_a, cell_b, changed_cells):
        """
        After an action (cell_a, cell_b), record which cells changed.
        changed_cells: list of flat cell indices that changed color.
        """
        # Record co-occurrences among changed cells
        for i in range(len(changed_cells)):
            for j in range(i+1, len(changed_cells)):
                ci, cj = changed_cells[i], changed_cells[j]
                self.co_occurrence[ci][cj] += 1
                self.co_occurrence[cj][ci] += 1
        
        # Record what changed when each cell was activated
        self.activation_effects[cell_a].append(set(changed_cells))
        self.activation_effects[cell_b].append(set(changed_cells))
        
        # Generate disambiguation experiments for frequent co-occurrences
        self._update_pending_experiments()
    
    def _update_pending_experiments(self):
        """
        For any pair (X, Y) that always co-occur, generate experiment:
        "Activate X with a neutral cell (not the usual partner). Does Y change?"
        
        This is the experiment that distinguishes:
        H1 (common cause): X alone → no Y change
        H2 (causal chain): X alone → Y changes
        """
        self.pending_experiments = []
        threshold = 3  # Need at least 3 co-occurrences to care
        
        for i in range(self.num_cells):
            for j in range(i+1, self.num_cells):
                if self.co_occurrence[i][j] >= threshold:
                    # These two always change together — need to test each alone
                    # Has cell i ever been activated WITHOUT j changing?
                    i_tested_alone = False
                    for effects in self.activation_effects[i]:
                        if j not in effects and len(effects) > 0:
                            i_tested_alone = True
                            break
                    
                    if not i_tested_alone:
                        self.pending_experiments.append((i, j))
                    
                    j_tested_alone = False
                    for effects in self.activation_effects[j]:
                        if i not in effects and len(effects) > 0:
                            j_tested_alone = True
                            break
                    
                    if not j_tested_alone:
                        self.pending_experiments.append((j, i))
    
    def get_disambiguation_action(self, rng):
        """
        If there are pending disambiguation experiments, return one.
        Returns: (cell_to_activate, cell_to_check) or None if no experiments needed.
        
        The agent should activate cell_to_activate with a NEUTRAL partner
        (not the usual co-occurring partner) and check if cell_to_check changes.
        """
        if self.pending_experiments:
            idx = rng.randint(len(self.pending_experiments))
            return self.pending_experiments[idx]
        return None
```

**2. Modify `select_action_pair` in C1C2AgentV2:**

```python
def select_action_pair(self) -> Tuple[int, int]:
    """
    V3: Hypothesis-discriminating curiosity.
    
    Priority 1: If there are pending disambiguation experiments, do one.
    Priority 2: Otherwise, use prediction-error curiosity (original mechanism).
    
    A disambiguation experiment = activate cell X with a NEUTRAL cell 
    (not cell X's usual co-occurrence partner). This tests whether X alone 
    causes the effect, or whether a common cause was responsible.
    """
    experiment = self.hypothesis_tracker.get_disambiguation_action(self.rng)
    
    if experiment is not None:
        cell_to_test, cell_to_check = experiment
        # Pick a neutral partner — any cell NOT associated with the co-occurrence
        neutral = self.rng.randint(self.num_cells)
        while neutral == cell_to_test or neutral == cell_to_check:
            neutral = self.rng.randint(self.num_cells)
        return cell_to_test, neutral
    
    # Fallback: original prediction-error curiosity
    # ... (existing curiosity code unchanged)
```

**3. After each learning step, update the hypothesis tracker:**

```python
def learn_pair(self, state, cell_a, cell_b, next_state):
    """Add hypothesis tracker update after existing learning code."""
    
    # ... (existing δ-gated learning code — unchanged) ...
    
    # V3 addition: track which cells changed
    delta = next_state - state  # state delta
    # Find cells where color changed (non-zero entries in the color portion)
    # State is 448 dims = 8*8*7, colors are first 6 of each 7-dim block
    changed_cells = []
    for cell_idx in range(64):
        row, col = cell_idx // 8, cell_idx % 8
        flat_start = (row * 8 + col) * 7  # 7 dims per cell
        color_delta = delta[flat_start:flat_start+6]  # first 6 = color one-hot
        if np.any(np.abs(color_delta) > 0.01):
            changed_cells.append(cell_idx)
    
    self.hypothesis_tracker.observe(cell_a, cell_b, changed_cells)
```

**4. Add `self.hypothesis_tracker` to `__init__`:**

```python
def __init__(self, ...):
    # ... existing init code ...
    self.hypothesis_tracker = CausalHypothesisTracker(num_cells=self.num_cells)
    self.rng = np.random.RandomState(42)
```

### What NOT to change:
- Environment (environment_v2.py) — unchanged
- Rules (rules_v2.py) — unchanged  
- Evaluation (metrics_v2.py) — unchanged
- Uniform agent — unchanged (it stays as the no-hypothesis-tracking baseline)
- LLM baseline — unchanged
- Error analysis — unchanged
- δ-gated learning — unchanged (still the core learning mechanism)
- C1 expansion — unchanged (still triggers on structured errors)

### The logic:

The agent observes S+X → T1 changes, T2 changes (several times).
Hypothesis tracker notes: T1 and T2 co-occur 3+ times.
Hypothesis tracker asks: "Has T1 ever been activated WITHOUT T2 changing?"
Answer: No → pending experiment: activate T1 with neutral cell.
Next action selection: disambiguation experiment takes priority.
Agent activates T1 + neutral. Observes: T2 does NOT change.
δ is LOW (predicted nothing, got nothing) — but the HYPOTHESIS TRACKER 
now knows T1 alone doesn't cause T2.
The world model updates accordingly.

### Run after applying:

```bash
cd "C:\Users\chari\OneDrive\Documents\C1C2 model\c1c2-test"
python run_v2.py --level 1 --steps 500 --seeds 10
```

Expected: C1/C2 beats_correlation should jump from 0% to 60-80%.
The uniform agent stays at 0% because it has no hypothesis tracker.
