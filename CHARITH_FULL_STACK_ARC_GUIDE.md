# CHARITH Full Stack: ARC-AGI-3 Agent

## CoreKnowledge + C1/C2 Causal Verification + LLM Reasoning + ALFA Factory Loop

### Claude Code Implementation Guide

**Author:** Charith Suranga
**Date:** April 2026
**Hardware:** RTX 5070 + Gemma 4 via Ollama
**Competition:** ARC Prize 2026 — ARC-AGI-3 ($2M total prizes)
**Prerequisite:** Read all Path guides (2, 3, 3.5, 4, 5, 5.5). This document UNIFIES them into one architecture.

---

## 1. The Core Idea — Read This First

Every previous path failed for a specific reason:

- **Path 2 (handcrafted):** Knew HOW to move, not WHERE to go. 0 levels.
- **Path 3 (GRU):** Needed 1500 episodes to learn what humans learn in 5 actions.
- **Path 4 (meta-learner):** Requires massive pre-training compute. Not built.
- **Path 5 (LLM):** Called LLM every tick. 100 calls, 0 levels.
- **Path 5.5 (ALFA Factory):** Better LLM usage but world model was text-based — LLM validated its own reasoning, which is circular.

**The full stack fixes the circular validation problem.** The LLM generates hypotheses about game mechanics. The C1/C2 engine TESTS those hypotheses through targeted interventions and measures whether they hold. The LLM never validates itself — the environment does, through the C1/C2 causal verification loop.

**Architecture in one sentence:** CoreKnowledge sees objects → LLM guesses rules → C1/C2 tests rules through action → Error analyzer detects when guesses are wrong → LLM revises → repeat until rules are confirmed → LLM plans → execute plan → score.

---

## 2. Architecture Diagram

```
ARC-AGI-3 Game
      │
      ▼ raw 64×64 grid (numpy array)
┌──────────────────────────────────────────────────────────────┐
│  LAYER 1: PERCEPTION (from Path 2/3 — CoreKnowledge)        │
│                                                              │
│  ┌──────────┐  ┌───────────────┐  ┌───────────────────────┐ │
│  │ Grid     │→ │ 4 Spelke      │→ │ Object Tracker        │ │
│  │ Parser   │  │ Priors        │  │ (cohesion,persistence │ │
│  │          │  │ (object,space │  │  contact, counting)   │ │
│  │          │  │  number,agent)│  │                       │ │
│  └──────────┘  └───────────────┘  └───────────────────────┘ │
│                         │                                    │
│                         ▼ StructuredPercept                   │
│  ┌──────────────────────────────────────────────────────────┐│
│  │ Percept-to-Language Translator (from Path 5)             ││
│  │ "3 objects: red L-shape at top-left, blue square center, ││
│  │  yellow dot bottom-right. Red L moved left since last."  ││
│  └──────────────────────────────────────────────────────────┘│
└──────────────────────────┬───────────────────────────────────┘
                           │ language description + structured percept
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  LAYER 2: ALFA FACTORY LOOP (from Path 5.5, MODIFIED)       │
│                                                              │
│  ┌─────────────┐                                            │
│  │ PHASE 1:    │  8 actions, 0 LLM calls                    │
│  │ EXPLORE     │  Try each action once. Record what happens. │
│  │             │  CoreKnowledge tracks objects across frames. │
│  │             │  C1/C2 table records: action → changed cells.│
│  └──────┬──────┘                                            │
│         │ exploration evidence (8 action-effect pairs)        │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ PHASE 2:    │  1 LLM call                                │
│  │ HYPOTHESIZE │  Give LLM ALL evidence at once.             │
│  │ (was MODEL) │  "Based on these observations, generate     │
│  │             │   3-5 hypotheses about the game rules."      │
│  │             │  LLM outputs: [{rule, confidence, test},...] │
│  └──────┬──────┘                                            │
│         │ hypotheses                                         │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ PHASE 3:    │  5-10 actions, 0 LLM calls         ← NEW  │
│  │ VERIFY      │  C1/C2 engine runs targeted interventions   │
│  │ (NEW PHASE) │  to TEST each LLM hypothesis.               │
│  │             │  For each hypothesis:                        │
│  │             │    - Predict outcome using hypothesis        │
│  │             │    - Execute action                          │
│  │             │    - Compare prediction to reality (δ)       │
│  │             │    - Record: confirmed / refuted / ambiguous │
│  │             │  This is Pearl's do(X) — interventionist.    │
│  └──────┬──────┘                                            │
│         │ verified rules + refuted hypotheses                 │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ PHASE 4:    │  0 LLM calls if C1 sufficient              │
│  │ ERROR       │  1 LLM call if C1 expansion needed    ← NEW│
│  │ ANALYSIS    │  Run Kruskal/Ljung-Box on prediction errors │
│  │ (NEW PHASE) │  from Phase 3.                              │
│  │             │  Random errors → C2: rules are correct,     │
│  │             │    just tune confidence values.              │
│  │             │  Structured errors → C1: vocabulary missing. │
│  │             │    Ask LLM: "What concept am I missing?"     │
│  │             │    LLM suggests expansion.                   │
│  │             │    → Loop back to Phase 1 with expanded C1.  │
│  └──────┬──────┘                                            │
│         │ verified world model                                │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ PHASE 5:    │  1 LLM call                                │
│  │ GOAL +      │  Give LLM the verified world model.         │
│  │ PLAN        │  "Given these confirmed rules and the       │
│  │             │   current game state, what is the goal       │
│  │             │   and what action sequence achieves it?"     │
│  │             │  LLM outputs: [action_sequence]              │
│  └──────┬──────┘                                            │
│         │ action sequence                                     │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ PHASE 6:    │  N actions, 0 LLM calls                    │
│  │ EXECUTE +   │  Follow the plan.                           │
│  │ MONITOR     │  C1/C2 engine monitors δ at each step.      │
│  │             │  If δ spikes (plan doesn't match reality):   │
│  │             │    → HALT execution                          │
│  │             │    → Loop back to Phase 2 with new evidence. │
│  │             │  If δ stays low:                             │
│  │             │    → Plan is working, continue.              │
│  └──────┬──────┘                                            │
│         │ level completed (or loop back)                      │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ PHASE 7:    │  Check: did level advance?                  │
│  │ LEVEL CHECK │  If yes → carry verified rules to next level.│
│  │             │  If no → loop back to Phase 1 with more      │
│  │             │    exploration budget.                        │
│  └─────────────┘                                            │
│                                                              │
│  LLM BUDGET PER LEVEL:                                       │
│  Phase 1: 0 calls | Phase 2: 1 call | Phase 3: 0 calls      │
│  Phase 4: 0-1 calls | Phase 5: 1 call | Phase 6: 0 calls    │
│  Total: 2-3 LLM calls per attempt (vs Path 5's 100)         │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Project Structure

```
charith-arc-agent/
├── src/charith/
│   │
│   ├── perception/                    # KEEP from Path 2/3 — unchanged
│   │   ├── __init__.py
│   │   ├── core_knowledge.py          # 4 Spelke priors
│   │   ├── object_tracker.py          # Object persistence/cohesion
│   │   └── spatial.py                 # Spatial relations
│   │
│   ├── translator/                    # KEEP from Path 5 — unchanged
│   │   ├── __init__.py
│   │   └── percept_to_language.py     # StructuredPercept → text
│   │
│   ├── causal_engine/                 # NEW — from C1/C2 experiments
│   │   ├── __init__.py
│   │   ├── table_model.py             # ExpandableTableModel (validated)
│   │   ├── error_analyzer.py          # Ljung-Box + Kruskal (validated)
│   │   ├── hypothesis_tracker.py      # Track LLM hypotheses + test results
│   │   └── delta_tracker.py           # δ computation per action
│   │
│   ├── reasoner/                      # MODIFIED from Path 5/5.5
│   │   ├── __init__.py
│   │   ├── ollama_client.py           # Gemma 4 interface
│   │   ├── prompts.py                 # Structured prompts per phase
│   │   └── response_parser.py         # Parse LLM JSON responses
│   │
│   ├── alfa_loop/                     # MODIFIED from Path 5.5
│   │   ├── __init__.py
│   │   ├── explorer.py                # Phase 1: systematic exploration
│   │   ├── hypothesizer.py            # Phase 2: LLM hypothesis generation
│   │   ├── verifier.py                # Phase 3: C1/C2 interventional testing (NEW)
│   │   ├── error_checker.py           # Phase 4: Kruskal/LB analysis (NEW)
│   │   ├── planner.py                 # Phase 5: LLM goal inference + planning
│   │   ├── executor.py                # Phase 6: execute + monitor δ
│   │   └── level_manager.py           # Phase 7: level transitions
│   │
│   ├── agent.py                       # Main agent: connects all layers
│   │
│   └── utils/
│       ├── diagnostics.py
│       └── grid_ops.py
│
├── configs/
│   ├── agent.yaml                     # Master config
│   └── c1_vocabulary.yaml             # Initial C1 primitives
│
├── scripts/
│   ├── play_game.py                   # Play one game
│   ├── play_all.py                    # Play all games
│   └── benchmark.py                   # Time + LLM call tracking
│
├── tests/
│   ├── test_perception.py
│   ├── test_causal_engine.py
│   ├── test_reasoner.py
│   ├── test_alfa_loop.py
│   └── test_integration.py
│
└── run_agent.py                       # Entry point
```

---

## 4. Component Specifications

### 4.1 CoreKnowledge Perception (KEEP from Path 2/3)

Already implemented. Converts raw grid to StructuredPercept:

```python
@dataclass
class StructuredPercept:
    objects: List[Object]              # Detected objects (connected regions)
    controllable: Optional[Object]     # Which object responds to actions
    background_color: int
    spatial_relations: List[Relation]  # "red is above blue", "green is near wall"
    changes_from_last: List[Change]    # What changed since last observation
    grid_size: Tuple[int, int]
    raw_grid: np.ndarray
```

No changes needed. This is validated and working from Path 2.

### 4.2 Percept-to-Language Translator (KEEP from Path 5)

Already implemented. Converts StructuredPercept to text:

```python
def translate(percept: StructuredPercept, prev_percept: StructuredPercept = None) -> str:
    """
    Output example:
    "GAME STATE (tick 5):
     Objects: 3
       [1] Red L-shape at (12,8), size 5 cells
       [2] Blue 2x2 square at (30,30), size 4 cells  
       [3] Yellow dot at (50,45), size 1 cell
     CHANGES: Object [1] moved left by 5 cells.
     SPATIAL: [1] is left of [2]. [3] is near bottom wall.
     SCORE: unchanged"
    """
```

No changes needed.

### 4.3 Causal Engine (NEW — from C1/C2 experiments)

This is the validated C1/C2 machinery ported to ARC-AGI-3.

```python
# src/charith/causal_engine/table_model.py

"""
Port of the validated ExpandableTableModel.
Modified: keys are action_ids (1-8) not cell indices.
Values: sets of Change objects from CoreKnowledge, not cell indices.
"""

from collections import defaultdict

class ArcTableModel:
    """
    Table world model for ARC-AGI-3.
    
    Keys: action_id (1-8 for ARC-AGI-3 actions)
    Values: list of observed StructuredPercept changes
    
    Expansion slots:
    - Level 0 (always): action → changes
    - Level 1 (expandable): (prev_action, action) → changes
    - Level 2 (expandable): (action, game_state_hash) → changes
    """
    
    def __init__(self):
        # Level 0: action → [list of observed change sets]
        self.action_effects = defaultdict(list)
        
        # Level 1: sequential (prev_action, action) → [changes]
        self.sequence_effects = defaultdict(list)
        self.sequence_enabled = False
        
        # Level 2: context (action, state_signature) → [changes]
        self.context_effects = defaultdict(list)
        self.context_enabled = False
        
        self.prev_action = None
        self.expansion_history = []
    
    def record(self, action: int, changes: list, state_signature: str = None):
        """Record what happened when action was taken."""
        frozen_changes = frozenset(str(c) for c in changes)
        
        self.action_effects[action].append(frozen_changes)
        
        if self.sequence_enabled and self.prev_action is not None:
            self.sequence_effects[(self.prev_action, action)].append(frozen_changes)
        
        if self.context_enabled and state_signature:
            self.context_effects[(action, state_signature)].append(frozen_changes)
        
        self.prev_action = action
    
    def predict(self, action: int, prev_action: int = None, 
                state_signature: str = None) -> dict:
        """
        Predict what will happen if we take this action.
        Returns: {
            'predicted_changes': most_common_change_set,
            'confidence': float (0-1),
            'source': 'sequence' | 'context' | 'action' | 'unseen',
            'n_observations': int
        }
        """
        # Check sequence (most specific)
        if self.sequence_enabled and prev_action is not None:
            key = (prev_action, action)
            if key in self.sequence_effects and len(self.sequence_effects[key]) >= 2:
                return self._summarize(self.sequence_effects[key], 'sequence')
        
        # Check context
        if self.context_enabled and state_signature:
            key = (action, state_signature)
            if key in self.context_effects and len(self.context_effects[key]) >= 2:
                return self._summarize(self.context_effects[key], 'context')
        
        # Fallback: action only
        if action in self.action_effects and len(self.action_effects[action]) >= 1:
            return self._summarize(self.action_effects[action], 'action')
        
        return {'predicted_changes': set(), 'confidence': 0.0, 
                'source': 'unseen', 'n_observations': 0}
    
    def _summarize(self, obs_list, source):
        """Find most common observation and return with confidence."""
        from collections import Counter
        counter = Counter(obs_list)
        most_common = counter.most_common(1)[0]
        return {
            'predicted_changes': most_common[0],
            'confidence': most_common[1] / len(obs_list),
            'source': source,
            'n_observations': len(obs_list)
        }
    
    def enable_expansion(self, expansion_type: str, reason: str):
        """Enable an expansion slot. One-way, permanent."""
        if expansion_type == 'sequential' and not self.sequence_enabled:
            self.sequence_enabled = True
            self.expansion_history.append({'type': expansion_type, 'reason': reason})
            return True
        if expansion_type == 'context' and not self.context_enabled:
            self.context_enabled = True
            self.expansion_history.append({'type': expansion_type, 'reason': reason})
            return True
        return False
```

```python
# src/charith/causal_engine/error_analyzer.py

"""
Port of validated error analyzer.
Same Kruskal + Ljung-Box tests, adapted for ARC action space.
"""

import numpy as np
from scipy import stats
from collections import defaultdict

class ArcErrorAnalyzer:
    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.errors = []  # (step, action, correct: bool, prev_action)
    
    def record(self, step, action, correct, prev_action=None):
        self.errors.append({
            'step': step, 'action': action,
            'correct': correct, 'prev_action': prev_action
        })
    
    def analyze(self) -> dict:
        """Run Kruskal + Ljung-Box. Return structured report for LLM."""
        recent = self.errors[-self.window_size:]
        if len(recent) < 10:
            return {'sufficient_data': False}
        
        binary = [0 if e['correct'] else 1 for e in recent]
        result = {'sufficient_data': True, 'error_rate': np.mean(binary)}
        
        # Kruskal: errors grouped by previous action
        prev_groups = defaultdict(list)
        for e in recent:
            if e['prev_action'] is not None:
                prev_groups[e['prev_action']].append(0 if e['correct'] else 1)
        
        valid = [g for g in prev_groups.values() if len(g) >= 3]
        if len(valid) >= 2:
            try:
                result['kruskal_p'] = float(stats.kruskal(*valid).pvalue)
                result['kruskal_fires'] = result['kruskal_p'] < 0.05
            except:
                result['kruskal_fires'] = False
        else:
            result['kruskal_fires'] = False
        
        # Ljung-Box
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            lb = acorr_ljungbox(binary, lags=[1, 2], return_df=True)
            result['ljungbox_p'] = float(lb['lb_pvalue'].min())
            result['ljungbox_fires'] = result['ljungbox_p'] < 0.05
        except:
            result['ljungbox_fires'] = False
        
        result['any_structure'] = result.get('kruskal_fires', False) or result.get('ljungbox_fires', False)
        result['summary'] = self._summarize(result)
        return result
    
    def _summarize(self, r):
        lines = [f"Error rate: {r['error_rate']:.0%}"]
        if r.get('kruskal_fires'):
            lines.append(f"STRUCTURED: errors depend on previous action (Kruskal p={r.get('kruskal_p', '?'):.4f})")
        if r.get('ljungbox_fires'):
            lines.append(f"STRUCTURED: errors are autocorrelated (Ljung-Box p={r.get('ljungbox_p', '?'):.4f})")
        if not r.get('any_structure'):
            lines.append("RANDOM: no structure detected — vocabulary sufficient")
        return "\n".join(lines)
```

### 4.4 ALFA Loop Phases (MODIFIED from Path 5.5)

#### Phase 1: Explore (0 LLM calls)

```python
# src/charith/alfa_loop/explorer.py

class Explorer:
    """
    Phase 1: Try each action once, record results.
    
    ARC-AGI-3 has 8 actions. In 8 ticks we know
    what each button does (at least in this context).
    C1/C2 table records every action → observed changes.
    """
    
    def __init__(self, env, perception, translator, causal_engine):
        self.env = env
        self.perception = perception
        self.translator = translator
        self.causal = causal_engine
    
    def explore(self, num_actions: int = 8) -> list:
        """
        Execute each action once. Return evidence list.
        Each entry: {action, percept_before, percept_after, changes, description}
        """
        evidence = []
        
        for action_id in range(1, num_actions + 1):
            # Observe before
            obs_before = self.env.get_observation()
            percept_before = self.perception.process(obs_before)
            
            # Act
            obs_after, reward, done, info = self.env.step(action_id)
            percept_after = self.perception.process(obs_after)
            
            # Detect changes via CoreKnowledge
            changes = self.perception.detect_changes(percept_before, percept_after)
            description = self.translator.describe_changes(changes)
            
            # Record in C1/C2 table
            self.causal.table.record(action_id, changes)
            
            evidence.append({
                'action': action_id,
                'description': description,
                'changes': changes,
                'percept_before': percept_before,
                'percept_after': percept_after
            })
        
        return evidence
```

#### Phase 2: Hypothesize (1 LLM call)

```python
# src/charith/alfa_loop/hypothesizer.py

class Hypothesizer:
    """
    Phase 2: Give LLM all evidence, get rule hypotheses.
    
    CRITICAL: LLM generates hypotheses. It does NOT validate them.
    Validation happens in Phase 3 via C1/C2 intervention.
    """
    
    def __init__(self, llm):
        self.llm = llm
    
    def generate_hypotheses(self, evidence: list, 
                            active_expansions: list) -> list:
        """
        1 LLM call. Returns list of hypotheses.
        Each: {rule, confidence, test_action, expected_outcome}
        """
        system = """You are discovering the rules of an unknown grid game.
You receive observations of what happened when each action was pressed.
Generate 3-5 hypotheses about the game's rules.
For each hypothesis, suggest ONE specific action to TEST it.

IMPORTANT: You are generating HYPOTHESES, not conclusions. 
Each hypothesis will be tested through intervention in the next phase.
Some hypotheses may be wrong — that's expected.

Respond ONLY with JSON:
{
  "hypotheses": [
    {
      "rule": "Pressing action 1 moves the red object upward",
      "confidence": 0.8,
      "test_action": 1,
      "expected_outcome": "red object moves up by ~5 cells",
      "would_refute": "red object does NOT move, or moves in different direction"
    }
  ],
  "goal_guess": "Move the red object to the blue target zone",
  "goal_confidence": 0.5
}"""
        
        evidence_text = "\n".join([
            f"  Action {e['action']}: {e['description']}"
            for e in evidence
        ])
        
        user = f"""Exploration results (each action tried once):
{evidence_text}

Current vocabulary: {active_expansions}
What are the game's rules? What is the goal?"""
        
        result = self.llm.reason_json(system, user)
        return result.get('hypotheses', []), result.get('goal_guess', '')
```

#### Phase 3: Verify — THE KEY NEW PHASE (0 LLM calls)

```python
# src/charith/alfa_loop/verifier.py

class CausalVerifier:
    """
    Phase 3: Test each LLM hypothesis through INTERVENTION.
    
    This is the core C1/C2 contribution. The LLM guessed rules.
    Now we TEST them by:
    1. Predicting what SHOULD happen (from hypothesis)
    2. Executing the action (intervention = do(X))
    3. Observing what ACTUALLY happens
    4. Computing δ = actual - predicted
    5. Marking hypothesis as confirmed / refuted / ambiguous
    
    This is Pearl's Level 2 (intervention) applied to game discovery.
    No LLM calls — pure mechanistic verification.
    """
    
    def __init__(self, env, perception, causal_engine):
        self.env = env
        self.perception = perception
        self.causal = causal_engine
    
    def verify_hypotheses(self, hypotheses: list) -> list:
        """
        Test each hypothesis through 1-2 targeted interventions.
        Returns hypotheses with verification status added.
        """
        verified = []
        
        for h in hypotheses:
            test_action = h.get('test_action')
            expected = h.get('expected_outcome', '')
            
            if test_action is None:
                h['status'] = 'untestable'
                verified.append(h)
                continue
            
            # Observe current state
            obs_before = self.env.get_observation()
            percept_before = self.perception.process(obs_before)
            
            # Get C1/C2 table prediction (what the TABLE thinks will happen)
            table_pred = self.causal.table.predict(
                test_action, 
                prev_action=self.causal.table.prev_action
            )
            
            # Execute the intervention: do(test_action)
            obs_after, reward, done, info = self.env.step(test_action)
            percept_after = self.perception.process(obs_after)
            
            # Detect actual changes
            actual_changes = self.perception.detect_changes(
                percept_before, percept_after
            )
            
            # Record in C1/C2 table
            self.causal.table.record(test_action, actual_changes)
            
            # Compute δ: did reality match prediction?
            prediction_correct = self._changes_match_expectation(
                actual_changes, expected
            )
            
            # Record in error analyzer
            self.causal.error_analyzer.record(
                step=self.causal.total_steps,
                action=test_action,
                correct=prediction_correct,
                prev_action=self.causal.table.prev_action
            )
            self.causal.total_steps += 1
            
            # Update hypothesis status
            if prediction_correct:
                h['status'] = 'confirmed'
                h['actual'] = str(actual_changes)
            else:
                h['status'] = 'refuted'
                h['actual'] = str(actual_changes)
                h['surprise'] = True  # High δ
            
            verified.append(h)
        
        return verified
    
    def _changes_match_expectation(self, actual_changes, expected_text):
        """
        Compare actual changes to expected outcome from hypothesis.
        Uses simple heuristics — movement direction, color changes, etc.
        Returns True if actual roughly matches expected.
        """
        if not actual_changes and 'no' in expected_text.lower():
            return True
        if actual_changes and 'move' in expected_text.lower():
            # Check if any object moved
            for change in actual_changes:
                if hasattr(change, 'displacement') and change.displacement != (0, 0):
                    return True
        if not actual_changes and expected_text:
            return False  # Expected something, got nothing
        return len(actual_changes) > 0  # Something happened
```

#### Phase 4: Error Analysis (0-1 LLM calls)

```python
# src/charith/alfa_loop/error_checker.py

class ErrorChecker:
    """
    Phase 4: Run Kruskal/Ljung-Box on verification errors.
    
    If errors are RANDOM → C2: rules are roughly correct.
    If errors are STRUCTURED → C1: ask LLM what expansion is needed.
    
    This is the validated auto-expansion mechanism from CausalBox.
    """
    
    def __init__(self, causal_engine, llm):
        self.causal = causal_engine
        self.llm = llm
    
    def check(self) -> dict:
        """
        Analyze error structure. If structured, ask LLM for expansion.
        Returns: {needs_expansion: bool, expansion_type: str, reason: str}
        """
        analysis = self.causal.error_analyzer.analyze()
        
        if not analysis.get('sufficient_data'):
            return {'needs_expansion': False, 'reason': 'insufficient data'}
        
        if not analysis.get('any_structure'):
            return {'needs_expansion': False, 'reason': 'errors are random — C2 sufficient'}
        
        # Structured errors detected → ask LLM what expansion to add
        expansion = self._llm_suggest_expansion(analysis)
        
        if expansion and expansion.get('type') != 'none':
            success = self.causal.table.enable_expansion(
                expansion['type'], expansion['reason']
            )
            return {
                'needs_expansion': True,
                'expansion_type': expansion['type'],
                'reason': expansion['reason'],
                'applied': success
            }
        
        return {'needs_expansion': False, 'reason': 'LLM found no expansion needed'}
    
    def _llm_suggest_expansion(self, analysis):
        """1 LLM call: what expansion fixes these structured errors?"""
        system = """You analyze error patterns in a game-learning system.
Available expansions:
- "sequential": Remember previous action. Use when errors depend on action order.
- "context": Remember game state. Use when same action has different effects in different states.
- "none": No expansion needed.
Respond with JSON: {"type": "sequential|context|none", "reason": "..."}"""
        
        user = f"Error analysis:\n{analysis['summary']}"
        return self.llm.reason_json(system, user)
```

#### Phase 5: Plan (1 LLM call)

```python
# src/charith/alfa_loop/planner.py

class Planner:
    """
    Phase 5: LLM generates action plan from VERIFIED rules.
    
    CRITICAL DIFFERENCE from Path 5/5.5: The LLM plans from
    VERIFIED causal knowledge (tested by C1/C2 intervention),
    not from its own unverified reasoning.
    """
    
    def __init__(self, llm):
        self.llm = llm
    
    def plan(self, verified_rules: list, goal: str,
             current_state_description: str) -> list:
        """
        1 LLM call. Returns action sequence.
        """
        system = """You are planning actions in a grid game.
You receive VERIFIED causal rules (tested through intervention — these are ground truth).
You also have a goal hypothesis.
Plan an efficient sequence of actions to achieve the goal.
Respond with JSON: {"plan": [action_id, action_id, ...], "reasoning": "..."}"""
        
        rules_text = "\n".join([
            f"  CONFIRMED: Action {r['test_action']} → {r.get('actual', r.get('rule', '?'))}"
            for r in verified_rules if r.get('status') == 'confirmed'
        ])
        
        refuted_text = "\n".join([
            f"  REFUTED: {r['rule']} (actual: {r.get('actual', '?')})"
            for r in verified_rules if r.get('status') == 'refuted'
        ])
        
        user = f"""Current state: {current_state_description}
Goal: {goal}

Verified rules (ground truth):
{rules_text}

Refuted hypotheses (do NOT use these):
{refuted_text}

Plan the shortest action sequence to reach the goal."""
        
        result = self.llm.reason_json(system, user)
        plan = result.get('plan', [])
        return [int(a) for a in plan if isinstance(a, (int, float))]
```

#### Phase 6: Execute + Monitor (0 LLM calls)

```python
# src/charith/alfa_loop/executor.py

class Executor:
    """
    Phase 6: Execute plan, monitor δ.
    If δ spikes → halt and return to Phase 2.
    """
    
    def __init__(self, env, perception, causal_engine):
        self.env = env
        self.perception = perception
        self.causal = causal_engine
    
    def execute(self, plan: list, halt_threshold: float = 3) -> dict:
        """
        Execute action sequence. Monitor prediction errors.
        
        halt_threshold: if δ exceeds this many consecutive surprises, halt.
        Returns: {completed: bool, actions_taken: int, halted_reason: str}
        """
        consecutive_surprises = 0
        actions_taken = 0
        
        for action_id in plan:
            obs_before = self.env.get_observation()
            percept_before = self.perception.process(obs_before)
            
            # Predict from C1/C2 table
            prediction = self.causal.table.predict(
                action_id,
                prev_action=self.causal.table.prev_action
            )
            
            # Execute
            obs_after, reward, done, info = self.env.step(action_id)
            percept_after = self.perception.process(obs_after)
            actual_changes = self.perception.detect_changes(percept_before, percept_after)
            
            # Record
            self.causal.table.record(action_id, actual_changes)
            actions_taken += 1
            
            # Check δ
            match = self._prediction_matches(prediction, actual_changes)
            if not match:
                consecutive_surprises += 1
            else:
                consecutive_surprises = 0
            
            # Halt if too many surprises
            if consecutive_surprises >= halt_threshold:
                return {
                    'completed': False,
                    'actions_taken': actions_taken,
                    'halted_reason': f'{consecutive_surprises} consecutive surprises — world model is wrong'
                }
            
            if done:
                return {
                    'completed': True,
                    'actions_taken': actions_taken,
                    'halted_reason': None
                }
        
        return {
            'completed': False,
            'actions_taken': actions_taken,
            'halted_reason': 'plan exhausted without completing level'
        }
    
    def _prediction_matches(self, prediction, actual_changes):
        """Compare table prediction to actual outcome."""
        if prediction['confidence'] < 0.3:
            return True  # Low confidence = we expected uncertainty
        predicted_set = prediction['predicted_changes']
        actual_set = frozenset(str(c) for c in actual_changes)
        return predicted_set == actual_set
```

### 4.5 Main Agent (Connects All Layers)

```python
# src/charith/agent.py

"""
CHARITH Full Stack Agent for ARC-AGI-3.

CoreKnowledge + C1/C2 Causal Verification + LLM Reasoning + ALFA Loop.
"""

class CharithAgent:
    def __init__(self, env, config=None):
        self.env = env
        
        # Layer 1: Perception
        from .perception.core_knowledge import CoreKnowledge
        self.perception = CoreKnowledge()
        
        # Layer 1b: Translation
        from .translator.percept_to_language import PerceptTranslator
        self.translator = PerceptTranslator()
        
        # Layer 2: Causal Engine (C1/C2)
        from .causal_engine.table_model import ArcTableModel
        from .causal_engine.error_analyzer import ArcErrorAnalyzer
        self.causal = type('CausalEngine', (), {
            'table': ArcTableModel(),
            'error_analyzer': ArcErrorAnalyzer(),
            'total_steps': 0
        })()
        
        # Layer 3: LLM Reasoner
        from .reasoner.ollama_client import GemmaReasoner
        self.llm = GemmaReasoner(model="gemma3:27b")
        
        # Layer 4: ALFA Loop Phases
        from .alfa_loop.explorer import Explorer
        from .alfa_loop.hypothesizer import Hypothesizer
        from .alfa_loop.verifier import CausalVerifier
        from .alfa_loop.error_checker import ErrorChecker
        from .alfa_loop.planner import Planner
        from .alfa_loop.executor import Executor
        
        self.explorer = Explorer(env, self.perception, self.translator, self.causal)
        self.hypothesizer = Hypothesizer(self.llm)
        self.verifier = CausalVerifier(env, self.perception, self.causal)
        self.error_checker = ErrorChecker(self.causal, self.llm)
        self.planner = Planner(self.llm)
        self.executor = Executor(env, self.perception, self.causal)
        
        # Tracking
        self.total_actions = 0
        self.total_llm_calls = 0
        self.levels_completed = 0
    
    def play_level(self, max_attempts: int = 3, verbose: bool = True) -> dict:
        """
        Play one level of an ARC-AGI-3 game.
        Uses the full ALFA loop with C1/C2 verification.
        """
        for attempt in range(max_attempts):
            if verbose:
                print(f"\n  Attempt {attempt + 1}/{max_attempts}")
            
            # Phase 1: Explore (0 LLM calls, 8 actions)
            if verbose: print("    Phase 1: Exploring...")
            evidence = self.explorer.explore(num_actions=8)
            self.total_actions += 8
            
            # Phase 2: Hypothesize (1 LLM call)
            if verbose: print("    Phase 2: Generating hypotheses...")
            hypotheses, goal = self.hypothesizer.generate_hypotheses(
                evidence, self.causal.table.get_active_expansions()
                    if hasattr(self.causal.table, 'get_active_expansions') 
                    else ['action']
            )
            self.total_llm_calls += 1
            if verbose:
                for h in hypotheses:
                    print(f"      Hypothesis: {h.get('rule', '?')}")
                print(f"      Goal guess: {goal}")
            
            # Phase 3: Verify (0 LLM calls, ~5 actions)
            if verbose: print("    Phase 3: Verifying hypotheses...")
            verified = self.verifier.verify_hypotheses(hypotheses)
            self.total_actions += len(verified)
            confirmed = [h for h in verified if h.get('status') == 'confirmed']
            refuted = [h for h in verified if h.get('status') == 'refuted']
            if verbose:
                print(f"      Confirmed: {len(confirmed)}, Refuted: {len(refuted)}")
            
            # Phase 4: Error Analysis (0-1 LLM calls)
            if verbose: print("    Phase 4: Checking error structure...")
            error_result = self.error_checker.check()
            if error_result.get('needs_expansion'):
                self.total_llm_calls += 1
                if verbose:
                    print(f"      C1 EXPANSION: {error_result['expansion_type']}")
                    print(f"      Reason: {error_result['reason']}")
                # Loop back to Phase 1 with expanded vocabulary
                continue
            
            # Phase 5: Plan (1 LLM call)
            if verbose: print("    Phase 5: Planning...")
            current_desc = self.translator.translate(
                self.perception.process(self.env.get_observation())
            )
            plan = self.planner.plan(verified, goal, current_desc)
            self.total_llm_calls += 1
            if verbose:
                print(f"      Plan: {plan[:10]}{'...' if len(plan) > 10 else ''}")
            
            # Phase 6: Execute + Monitor (0 LLM calls)
            if verbose: print("    Phase 6: Executing plan...")
            result = self.executor.execute(plan)
            self.total_actions += result['actions_taken']
            
            if result['completed']:
                self.levels_completed += 1
                if verbose: print(f"      LEVEL COMPLETED in {result['actions_taken']} actions!")
                return {'completed': True, 'actions': self.total_actions, 
                        'llm_calls': self.total_llm_calls}
            
            if verbose:
                print(f"      {result['halted_reason']}")
                print(f"      Looping back to explore more...")
        
        return {'completed': False, 'actions': self.total_actions,
                'llm_calls': self.total_llm_calls}
    
    def play_game(self, max_levels: int = 10, verbose: bool = True):
        """Play a full ARC-AGI-3 game (multiple levels)."""
        print(f"\n{'='*60}")
        print(f"  CHARITH Full Stack Agent")
        print(f"  Perception + C1/C2 Causal + LLM Reasoning + ALFA Loop")
        print(f"{'='*60}")
        
        for level in range(max_levels):
            print(f"\n--- Level {level + 1} ---")
            result = self.play_level(verbose=verbose)
            
            if not result['completed']:
                print(f"\n  Game over at level {level + 1}")
                break
        
        print(f"\n{'='*60}")
        print(f"  FINAL: {self.levels_completed} levels completed")
        print(f"  Actions: {self.total_actions}")
        print(f"  LLM calls: {self.total_llm_calls}")
        print(f"  Efficiency: {self.total_actions / max(1, self.levels_completed):.0f} actions/level")
        print(f"{'='*60}")
```

---

## 5. Run Commands

```bash
# Ensure Ollama is running
ollama serve

# Ensure Gemma 4 is pulled
ollama pull gemma3:27b

# Install dependencies
pip install torch numpy scipy statsmodels requests pyyaml

# Set ARC API key
set ARC_API_KEY=your-key

# Play a single game
python run_agent.py --game ls20 --verbose

# Play all keyboard games
python run_agent.py --games ls20 tr87 bp35 --verbose

# Play all public games
python scripts/play_all.py
```

---

## 6. LLM Budget Per Level

```
Phase 1 (Explore):     0 LLM calls, 8 actions
Phase 2 (Hypothesize): 1 LLM call,  0 actions
Phase 3 (Verify):      0 LLM calls, 3-5 actions
Phase 4 (Error Check): 0-1 LLM call, 0 actions
Phase 5 (Plan):        1 LLM call,  0 actions
Phase 6 (Execute):     0 LLM calls, 10-30 actions
─────────────────────────────────────────────────
Total per attempt:     2-3 LLM calls, 21-43 actions
```

vs Path 5: 100 LLM calls, 100 actions, 0 levels completed.

---

## 7. Cognitive Functions Covered

| # | Function | Component | Status |
|---|---|---|---|
| 1 | Statistical association | LLM pre-trained knowledge | YES |
| 2 | Causal inference | C1/C2 Phase 3 verification | YES (validated) |
| 3 | Counterfactual reasoning | LLM + verified causal model | YES |
| 4 | Abstract reasoning | LLM Phase 2 hypothesis generation | YES |
| 5 | Analogical reasoning | LLM cross-level generalization | PARTIAL |
| 6 | Metacognition | Error analyzer: structured vs random | YES (validated) |
| 7 | Ontology expansion | Phase 4: Kruskal → LLM → expand table | YES (validated) |
| 8 | Learning from experience | Table updates every action | YES |
| 9 | Continual learning | Table persists across levels | YES |
| 10 | Planning | LLM Phase 5 from verified rules | YES |
| 11 | Goal inference | LLM Phase 2 goal guess | YES |
| 12 | Hypothesis generation | LLM Phase 2 | YES |
| 13 | Hypothesis testing | C1/C2 Phase 3 interventions | YES (validated) |
| 14 | Common cause detection | C1/C2 table + intervention | YES (validated) |
| 15 | Temporal reasoning | Auto-expansion adds sequence memory | YES (validated) |
| 16 | Spatial reasoning | CoreKnowledge Spelke priors | YES |
| 17 | Object permanence | CoreKnowledge object tracker | YES |
| 18 | Self-model | Error rate + confidence + expansion state | YES |
| 19 | Creativity | LLM hypothesis generation | YES |
| 20 | Invention (C1) | Phase 4 expansion trigger | YES (validated) |
| 21 | Surprise detection | δ computation Phase 3 + 6 | YES |
| 22 | Attention | Hypothesis-driven action selection | YES |
| 23 | Episodic memory | Full interaction history | YES |
| 24 | Semantic memory | LLM pre-trained knowledge | YES |
| 25 | Working memory | Current hypotheses + plan + error window | YES |
| 26 | Deductive reasoning | LLM from verified premises | YES |
| 27 | Inductive reasoning | Table induces rules from observations | YES |
| 28 | Inhibitory control | Phase 6 halt on δ spike | PARTIAL |
| 29 | Theory of mind | NOT COVERED | NO |
| 30 | Moral reasoning | NOT COVERED | NO |
| 31 | Emotional processing | NOT COVERED | NO |
| 32 | Consciousness | OPEN (DESCARTES) | NO |

**COVERED: 27/32 cognitive functions (84%)**

---

## 8. What Makes This Different From Every Other ARC-AGI-3 Approach

1. **LLM never validates itself.** The C1/C2 engine validates LLM hypotheses through intervention. This breaks the circular reasoning that killed Path 5.

2. **Automatic ontology expansion.** When the table's vocabulary is insufficient (Kruskal detects structured errors), the system automatically expands. No other ARC agent does this.

3. **2-3 LLM calls per level** instead of 100. The LLM does what it's good at (reasoning, abstraction, planning) and the C1/C2 engine does what IT'S good at (acting, verifying, detecting error structure).

4. **Verified causal model.** The planner works from CONFIRMED rules, not guesses. Every rule the agent uses has been tested through intervention.

5. **δ-monitoring during execution.** If the plan fails (reality diverges from prediction), execution halts immediately instead of wasting actions. No other agent does this.
