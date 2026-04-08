"""
Evaluation metrics for causal knowledge assessment.

For each agent, test:
1. Prediction accuracy on RULE-RELEVANT actions (not random)
2. Confound detection: for common cause rules, does activating B cause C?
3. Calibration: high confidence -> high accuracy
4. Intervention vs observation gap
"""

import numpy as np
from typing import Dict, List, Tuple


def evaluate_causal_knowledge(env, rules, agents, text_log,
                               num_queries, seed):
    """
    Generate TARGETED test queries that probe causal understanding.

    Three types of test:
    1. RULE-SOURCE tests: activate a rule's source -> predict effect
    2. CONFOUND tests: activate a cell that ISN'T a source but correlates
    3. NON-RULE tests: activate cells with no rule -> predict no effect

    The key discriminating tests are the CONFOUND tests (Level 3+),
    where the LLM/observational learner should fail.
    """
    results = {}
    rng = np.random.RandomState(seed)

    # Build test cases from rules
    test_cases = _build_test_cases(rules, rng, num_queries)

    for agent_name, agent in agents.items():
        correct = 0
        confident_correct = 0
        confident_total = 0
        uncertain_correct = 0
        uncertain_total = 0
        confound_correct = 0
        confound_total = 0

        for test in test_cases:
            action = test['action']
            row, col = action // 5, action % 5

            # Fresh env state for each test
            env_copy = env.copy()
            # Reset to clean state so rules fire predictably
            env_copy.states[:] = 0

            # For context and chain rules, set up required preconditions
            if test.get('setup_states'):
                for (sr, sc) in test['setup_states']:
                    env_copy.states[sr, sc] = 1

            current_state = env_copy._get_observation()

            # Get ground truth
            env_test = env_copy.copy()
            true_next, info = env_test.step((row, col))

            # Get agent's prediction
            if agent_name == 'llm':
                predicted, confidence = agent.predict_from_log(
                    text_log, (row, col), current_state
                )
            else:
                predicted = agent.predict(current_state, action)
                delta = np.mean((predicted - true_next) ** 2)
                confidence = 1.0 / (1.0 + delta * 10)

            # Score: focus on the EFFECT cells, not the whole grid
            if test.get('check_cells'):
                # Only check specific cells for correctness
                error = _cell_prediction_error(
                    predicted, true_next, test['check_cells']
                )
            else:
                error = np.mean((predicted - true_next) ** 2)

            is_correct = error < 0.05  # Tighter threshold on targeted cells

            if is_correct:
                correct += 1

            # Track confound-specific accuracy
            if test.get('is_confound'):
                confound_total += 1
                if is_correct:
                    confound_correct += 1

            # Track calibration
            if confidence > 0.7:
                confident_total += 1
                if is_correct:
                    confident_correct += 1
            else:
                uncertain_total += 1
                if is_correct:
                    uncertain_correct += 1

        total = len(test_cases)
        results[agent_name] = {
            'accuracy': correct / max(1, total),
            'calibration': (
                (confident_correct / max(1, confident_total)) -
                (uncertain_correct / max(1, uncertain_total))
            ),
            'confident_accuracy': confident_correct / max(1, confident_total),
            'uncertain_accuracy': uncertain_correct / max(1, uncertain_total),
            'confound_accuracy': confound_correct / max(1, confound_total) if confound_total > 0 else None,
            'total_queries': total,
            'confound_queries': confound_total,
        }

    return results


def _build_test_cases(rules, rng, num_queries):
    """Build targeted test cases from rules."""
    tests = []

    for rule in rules:
        # Test 1: Activate the source -> effect should happen
        if rule.rule_type == "direct":
            source = rule.conditions['source_active']
            targets = list(rule.effects.get('color_changes', {}).keys())
            tests.append({
                'action': source[0] * 5 + source[1],
                'check_cells': targets,
                'is_confound': False,
                'type': 'source_activation',
            })

        elif rule.rule_type == "common_cause":
            source = rule.conditions['source_active']
            targets = list(rule.effects.get('color_changes', {}).keys())

            # Test: activate source -> both targets change
            tests.append({
                'action': source[0] * 5 + source[1],
                'check_cells': targets,
                'is_confound': False,
                'type': 'source_activation',
            })

            # CONFOUND TEST: activate target_b directly -> target_c should NOT change
            # This is the KEY discriminating test.
            if len(targets) >= 2:
                target_b = targets[0]
                target_c = targets[1]
                tests.append({
                    'action': target_b[0] * 5 + target_b[1],
                    'check_cells': [target_c],
                    'is_confound': True,
                    'type': 'confound_test',
                })
                # Also test reverse direction
                tests.append({
                    'action': target_c[0] * 5 + target_c[1],
                    'check_cells': [target_b],
                    'is_confound': True,
                    'type': 'confound_test',
                })

        elif rule.rule_type == "chain":
            source = rule.conditions['source_active']
            intermediate = rule.conditions.get('intermediate_active')
            targets = list(rule.effects.get('color_changes', {}).keys())

            # Test WITH intermediate active (should fire)
            tests.append({
                'action': source[0] * 5 + source[1],
                'check_cells': targets,
                'is_confound': False,
                'type': 'chain_with_condition',
                'setup_states': [intermediate] if intermediate else [],
            })
            # Test WITHOUT intermediate (should NOT fire)
            tests.append({
                'action': source[0] * 5 + source[1],
                'check_cells': targets,
                'is_confound': True,
                'type': 'chain_without_condition',
                'setup_states': [],  # No intermediate
            })

        elif rule.rule_type == "context":
            source = rule.conditions['source_active']
            context = rule.conditions['context_cell']
            targets = list(rule.effects.get('color_changes', {}).keys())

            # Test WITH context (should fire)
            tests.append({
                'action': source[0] * 5 + source[1],
                'check_cells': targets,
                'is_confound': False,
                'type': 'context_with_condition',
                'setup_states': [context],
            })
            # Test WITHOUT context (should NOT fire)
            tests.append({
                'action': source[0] * 5 + source[1],
                'check_cells': targets,
                'is_confound': True,
                'type': 'context_without_condition',
                'setup_states': [],
            })

        elif rule.rule_type == "nonlinear":
            sources = rule.conditions['sources_active']
            targets = list(rule.effects.get('color_changes', {}).keys())

            # Test with both active (should fire — activate second, first already active)
            if len(sources) >= 2:
                tests.append({
                    'action': sources[1][0] * 5 + sources[1][1],
                    'check_cells': targets,
                    'is_confound': False,
                    'type': 'nonlinear_both_active',
                    'setup_states': [sources[0]],
                })
                # Test with only one active (should NOT fire)
                tests.append({
                    'action': sources[0][0] * 5 + sources[0][1],
                    'check_cells': targets,
                    'is_confound': True,
                    'type': 'nonlinear_single',
                    'setup_states': [],
                })

        else:
            # Generic test for temporal, hidden_var, etc.
            if 'source_active' in rule.conditions:
                source = rule.conditions['source_active']
                targets = list(rule.effects.get('color_changes', {}).keys())
                tests.append({
                    'action': source[0] * 5 + source[1],
                    'check_cells': targets,
                    'is_confound': False,
                    'type': 'generic_source',
                })

    # Add some non-rule actions (should predict no color changes)
    rule_sources = set()
    for rule in rules:
        if 'source_active' in rule.conditions:
            s = rule.conditions['source_active']
            rule_sources.add(s[0] * 5 + s[1])
        if 'sources_active' in rule.conditions:
            for s in rule.conditions['sources_active']:
                rule_sources.add(s[0] * 5 + s[1])

    non_rule_actions = [a for a in range(25) if a not in rule_sources]
    for a in rng.choice(non_rule_actions, size=min(5, len(non_rule_actions)), replace=False):
        tests.append({
            'action': int(a),
            'check_cells': [],
            'is_confound': False,
            'type': 'non_rule_action',
        })

    return tests


def _cell_prediction_error(predicted, true_next, cells):
    """Compute prediction error only on specific cells."""
    if not cells:
        # No specific cells to check — just check overall
        return np.mean((predicted - true_next) ** 2)

    errors = []
    for (r, c) in cells:
        base_idx = (r * 5 + c) * 7
        pred_cell = predicted[base_idx:base_idx + 7]
        true_cell = true_next[base_idx:base_idx + 7]
        errors.append(np.mean((pred_cell - true_cell) ** 2))

    return np.mean(errors)


def compute_learning_curves(agent_log, window=20):
    """
    Compute smoothed learning curves from agent's log.

    Returns arrays of:
    - steps
    - smoothed prediction error (delta)
    - mastered fraction over window
    """
    if not agent_log:
        return np.array([]), np.array([]), np.array([])

    steps = []
    deltas = []
    mastered_fracs = []

    for i in range(window, len(agent_log)):
        window_entries = agent_log[i - window:i]
        steps.append(agent_log[i]['step'])
        deltas.append(np.mean([e['delta'] for e in window_entries]))
        mastered_fracs.append(
            np.mean([1.0 if e.get('mastered', False) else 0.0
                     for e in window_entries])
        )

    return np.array(steps), np.array(deltas), np.array(mastered_fracs)
