"""
The cognitive loop connecting the C1/C2 mechanistic engine with the LLM reasoner.

Each tick:
1. C1/C2 engine acts and observes (mechanistic)
2. C1/C2 engine computes delta and tracks errors (mechanistic)
3. Every N steps: error analyzer runs statistical tests (mechanistic)
4. If structured errors detected: LLM reasons about what expansion is needed
5. C1/C2 engine executes the expansion (mechanistic)
6. LLM generates hypotheses about rules (reasoning)
7. C1/C2 engine tests hypotheses through targeted actions (mechanistic)
8. LLM plans action sequences toward goals (reasoning)
"""

import numpy as np
from ..engine.table_model import ExpandableTableModel
from ..engine.error_analyzer import ErrorAnalyzer
from ..reasoner.ollama_client import GemmaReasoner


class CognitiveLoop:
    def __init__(self, env, num_cells: int = 64, analysis_interval: int = 50,
                 model: str = "gemma4:latest", llm_enabled: bool = True):
        self.env = env
        self.num_cells = num_cells
        self.analysis_interval = analysis_interval

        # C1/C2 Engine (mechanistic)
        self.world_model = ExpandableTableModel(num_cells)
        self.error_analyzer = ErrorAnalyzer(window_size=analysis_interval)
        self.episodic_memory = []

        # LLM Reasoner (slow / abstract)
        self.llm_enabled = llm_enabled
        self.llm = GemmaReasoner(model=model) if llm_enabled else None
        if self.llm and not self.llm.is_available():
            print("  [WARNING] Ollama not reachable at localhost:11434 -- "
                  "LLM features will return empty results.")

        # Hypothesis tracking
        self.hypotheses = []
        self.active_plan = None
        self.goal = None

        # Tracking
        self.step = 0
        self.prev_cell = None
        self.llm_calls = 0
        self.expansions = []
        self.rule_fire_count = 0                     # total rule firings observed
        self.rule_fire_by_desc = {}                  # description -> count
        self.llm_expansion_responses = []            # raw LLM responses for expansion

    def run(self, num_steps: int, verbose: bool = True) -> dict:
        """Run the full cognitive loop."""
        obs = self.env.reset()

        for step in range(num_steps):
            self.step = step

            # ===== 1. SELECT ACTION =====
            cell = self._select_action()

            # ===== 2. ACT & OBSERVE =====
            next_obs, info = self.env.step(cell)
            state_before = info.get('state_before', obs)
            changed_cells = self._detect_changes(state_before, next_obs)

            # Track rule firings from env info
            for effect_desc in info.get('effects', []):
                self.rule_fire_count += 1
                self.rule_fire_by_desc[effect_desc] = \
                    self.rule_fire_by_desc.get(effect_desc, 0) + 1

            # ===== 3. CHECK PREDICTION & RECORD =====
            predicted_right = self._check_prediction(cell, changed_cells)
            self.world_model.record(cell, changed_cells)
            self.error_analyzer.record(
                step=step, cell=cell,
                predicted_right=predicted_right,
                prev_cell=self.prev_cell,
                changed_cells=changed_cells,
            )
            self.episodic_memory.append({
                'step': step, 'cell': cell, 'prev_cell': self.prev_cell,
                'changed': changed_cells, 'predicted_right': predicted_right,
            })

            # ===== 4. PERIODIC ANALYSIS + LLM REASONING =====
            if (step + 1) % self.analysis_interval == 0 and step > 0:
                self._analyze_and_reason(verbose)

            self.prev_cell = cell
            obs = next_obs

        return self._get_final_report()

    def _select_action(self) -> int:
        """
        Action selection priority:
        1. Follow active LLM plan if one exists
        2. Test an untested hypothesis
        3. Random exploration
        """
        # Priority 1: follow plan
        if self.active_plan and len(self.active_plan) > 0:
            return self.active_plan.pop(0)

        # Priority 2: test untested hypothesis
        if self.hypotheses:
            for h in self.hypotheses:
                if not h.get('tested', False):
                    h['tested'] = True
                    test_action = h.get('test_action')
                    if isinstance(test_action, (int, float)) and 0 <= test_action < self.num_cells:
                        return int(test_action)

        # Priority 3: random
        return int(np.random.randint(self.num_cells))

    def _analyze_and_reason(self, verbose: bool = True):
        """The cognitive cycle: analyze errors, reason, expand, hypothesize, plan."""
        analysis = self.error_analyzer.analyze()
        if not analysis.get('sufficient_data', False):
            return

        if verbose:
            print(f"\n  [Step {self.step}] Error analysis:")
            print(f"    Error rate: {analysis['error_rate']:.1%}")
            print(f"    Structured: {analysis['any_structure']}")

        # Always print the full error summary when verbose -- lets us see
        # what the LLM is actually receiving as input.
        if verbose:
            print("    --- Error report sent to LLM ---")
            for line in analysis.get('summary', '').split('\n'):
                print(f"      {line}")
            print("    --------------------------------")

        # Metacognition + Ontology Expansion
        if analysis['any_structure'] and self.llm_enabled:
            if verbose:
                print(f"    -> Structured errors detected!")
                print(f"    -> Asking LLM for expansion advice...")

            expansion, raw = self._llm_suggest_expansion(analysis)
            # Log the raw LLM response for later inspection
            self.llm_expansion_responses.append({
                'step': self.step,
                'raw': raw,
                'accepted': expansion is not None,
            })

            if verbose:
                print(f"    -> LLM raw response: {raw}")

            if expansion and expansion.get('type') and expansion['type'] != 'none':
                success = self.world_model.enable_expansion(
                    expansion['type'], expansion.get('reason', '')
                )
                if success:
                    self.expansions.append(expansion)
                    if verbose:
                        print(f"    -> C1 EXPANSION: {expansion['type']} "
                              f"({expansion.get('reason', '?')})")

        # Hypothesis Generation
        if self.llm_enabled:
            new_hypotheses = self._llm_generate_hypotheses()
            if new_hypotheses:
                self.hypotheses.extend(new_hypotheses)
                if verbose:
                    for h in new_hypotheses[:3]:
                        print(f"    -> Hypothesis: {h.get('description', '?')}")

            # Planning
            plan = self._llm_plan_actions()
            if plan:
                self.active_plan = plan
                if verbose:
                    print(f"    -> Plan: test cells {plan[:5]}...")

    def _llm_suggest_expansion(self, analysis: dict):
        """
        LLM reads the error analysis and suggests an expansion type.
        Returns (expansion_dict_or_None, raw_llm_response_dict) for diagnostics.
        """
        if not self.llm:
            return None, {'raw': '[LLM disabled]'}

        system = """You are a causal reasoning assistant. You analyze error patterns
in a learning system and suggest what representational expansion is needed.

Available expansions:
- "sequential": Add memory of previous action. Use when errors depend on what happened last step.
- "context": Add memory of grid state. Use when errors depend on which cells are already active.
- "spatial": Add memory of neighboring cells. Use when errors depend on cell position/proximity.

Respond with JSON: {"type": "sequential|context|spatial", "reason": "one sentence why"}
If no expansion is needed, respond: {"type": "none", "reason": "errors are random"}"""

        user = f"""Here is the error analysis from my learning system:

{analysis['summary']}

Current active representations: {self.world_model.get_active_expansions()}

Based on the error patterns, which expansion should I add to my vocabulary?"""

        result = self.llm.reason_json(system, user)
        self.llm_calls += 1

        if result.get('type') and result['type'] != 'none' and not result.get('parse_error'):
            return result, result
        return None, result

    def _llm_generate_hypotheses(self) -> list:
        """LLM proposes causal hypotheses from recent observations."""
        if not self.llm:
            return []

        recent = self.episodic_memory[-20:]
        interesting = [e for e in recent if len(e['changed']) > 0]
        if not interesting:
            return []

        obs_text = "\n".join([
            f"  Step {e['step']}: activated cell {e['cell']}"
            f" (prev={e['prev_cell']}), changed: {sorted(e['changed'])}"
            for e in interesting[-10:]
        ])

        system = """You are a scientist discovering causal rules in a grid world.
Each step, one cell is activated. Some activations cause other cells to change color.
Rules may depend on: which cell is activated, what was activated previously, or combinations.

Given recent observations, generate 1-3 hypotheses about what the causal rules might be.
For each hypothesis, suggest one specific action to TEST it.

Respond with JSON: {"hypotheses": [{"description": "...", "test_action": cell_number, "expected": "effect|no_effect"}, ...]}"""

        user = f"""Recent observations (cell activations and resulting changes):
{obs_text}

My current knowledge: {self.world_model.get_active_expansions()}
What hypotheses do you have about the causal rules? How should I test them?"""

        result = self.llm.reason_json(system, user, temperature=0.5)
        self.llm_calls += 1

        if result.get('parse_error'):
            return []
        return result.get('hypotheses', [])

    def _llm_plan_actions(self) -> list:
        """LLM plans an efficient sequence of actions to test untested hypotheses."""
        if not self.llm or not self.hypotheses:
            return None

        untested = [h for h in self.hypotheses if not h.get('tested')]
        if not untested:
            return None

        system = """You are planning experiments to test causal hypotheses in a grid world.
Given untested hypotheses, plan an efficient sequence of cell activations to test them.
Respond with JSON: {"plan": [cell_number, cell_number, ...], "reasoning": "..."}"""

        hyp_text = "\n".join([
            f"  - {h.get('description', '?')}: test cell {h.get('test_action', '?')}"
            for h in untested[:5]
        ])

        user = f"""Untested hypotheses:
{hyp_text}

Plan an efficient sequence of 5-10 cell activations to test these."""

        result = self.llm.reason_json(system, user)
        self.llm_calls += 1

        if result.get('parse_error'):
            return None

        plan = result.get('plan', [])
        valid_plan = [int(c) for c in plan
                      if isinstance(c, (int, float)) and 0 <= c < self.num_cells]
        return valid_plan if valid_plan else None

    def _detect_changes(self, state_before, state_after) -> set:
        """Detect which cells changed color between two observations.
        State layout: num_cells * 7 dims (6 color one-hot + 1 state bit).
        Compares by integer argmax of the color one-hot (exact match).
        """
        changed = set()
        for cell_idx in range(self.num_cells):
            start = cell_idx * 7
            color_before = state_before[start:start + 6]
            color_after = state_after[start:start + 6]
            if np.argmax(color_before) != np.argmax(color_after):
                changed.add(cell_idx)
        return changed

    def _check_prediction(self, cell: int, changed_cells: set) -> bool:
        """
        Check if the world model correctly predicted the outcome.
        - If nothing changed: did we predict no effects? (true if no false positives)
        - If something changed: did we predict each change? (true if no misses)
        """
        if not changed_cells:
            # Predicted nothing should change?
            # Quick check: scan all targets for any predicted-effect false positive
            for target in range(self.num_cells):
                pred, conf, _src = self.world_model.predict(cell, target, self.prev_cell)
                if pred and conf > 0.5:
                    return False
            return True
        else:
            # Did we predict each actual change?
            for target in changed_cells:
                pred, conf, _src = self.world_model.predict(cell, target, self.prev_cell)
                if not pred:
                    return False
            return True

    def _get_final_report(self) -> dict:
        return {
            'steps': self.step + 1,
            'llm_calls': self.llm_calls,
            'expansions': self.expansions,
            'active_representations': self.world_model.get_active_expansions(),
            'hypotheses_generated': len(self.hypotheses),
            'hypotheses_tested': sum(1 for h in self.hypotheses if h.get('tested')),
            'total_errors_recorded': len(self.error_analyzer.errors),
            'final_error_rate': self.error_analyzer.analyze().get('error_rate', 0),
            'episodic_memory_size': len(self.episodic_memory),
            # Diagnostic fields
            'rule_fire_count': self.rule_fire_count,
            'rule_fire_by_desc': dict(self.rule_fire_by_desc),
            'llm_expansion_responses': self.llm_expansion_responses,
        }

    def get_llm_counterfactual(self, question: str) -> str:
        """
        Counterfactual reasoning: ask the LLM "what would happen if...?"
        grounded in the world model's verified causal facts.
        """
        if not self.llm:
            return "[LLM disabled]"

        # Build causal summary from the table
        causal_facts = []
        for cell, obs_list in self.world_model.single_table.items():
            effects = {}
            for obs in obs_list:
                for changed_cell in obs:
                    effects[changed_cell] = effects.get(changed_cell, 0) + 1
            for target, count in effects.items():
                freq = count / len(obs_list)
                if freq > 0.5:
                    causal_facts.append(
                        f"Cell {cell} causes cell {target} to change "
                        f"({freq:.0%} of the time)"
                    )

        if self.world_model.sequence_enabled:
            for (prev, curr), obs_list in self.world_model.sequence_table.items():
                effects = {}
                for obs in obs_list:
                    for changed_cell in obs:
                        effects[changed_cell] = effects.get(changed_cell, 0) + 1
                for target, count in effects.items():
                    freq = count / len(obs_list)
                    if freq > 0.5:
                        causal_facts.append(
                            f"Cell {prev} THEN cell {curr} causes cell {target} "
                            f"to change ({freq:.0%})"
                        )

        system = """You are reasoning about a causal system. You have been given
verified causal facts discovered through intervention. Use ONLY these facts
to answer counterfactual questions. If the facts don't support an answer, say so."""

        facts_text = "\n".join(causal_facts) if causal_facts else "No causal facts discovered yet."
        user = f"""Verified causal facts:
{facts_text}

Question: {question}"""

        response = self.llm.reason(system, user)
        self.llm_calls += 1
        return response
