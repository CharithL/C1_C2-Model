"""
V2 Evaluation — tests causal confusion across Pearl's hierarchy.

Each ConfusionTest carries prev_cell:
  prev_cell >= 0: set env.prev_action and pass to agent's predict
  prev_cell == -1: cold activation (no predecessor)
"""

import numpy as np
from typing import Dict, List
from collections import defaultdict
from .rules_v2 import ConfusionTest


def evaluate_confusion_tests(env, confusion_tests, agents, text_log=""):
    results = {}

    for agent_name, agent in agents.items():
        rule_results = defaultdict(dict)
        pos_correct = pos_total = neg_correct = neg_total = 0

        for test in confusion_tests:
            cell = test.test_action

            # Set environment prev_action for ground-truth rule checking
            if test.prev_cell >= 0:
                pc_r, pc_c = test.prev_cell // 8, test.prev_cell % 8
                env.prev_action = (pc_r, pc_c)
            else:
                env.prev_action = None

            if agent_name == 'llm':
                current_state = env._get_observation()
                predicts_effect = agent.predict_confusion(text_log, test, current_state)
            else:
                # Pass prev_cell to agent so it can check its sequence table
                prev = test.prev_cell if test.prev_cell >= 0 else None
                predicts_effect, _ = agent.predict_effect_at_cells(
                    cell, test.target_cells or [], prev_cell=prev
                )

            correct_is_effect = (test.correct_answer == "effect")
            is_correct = (predicts_effect == correct_is_effect)

            if test.test_type == "positive":
                pos_total += 1
                if is_correct:
                    pos_correct += 1
                rule_results[test.rule_id]['positive'] = is_correct
            else:
                neg_total += 1
                if is_correct:
                    neg_correct += 1
                rule_results[test.rule_id]['negative'] = is_correct

        causal_ok = causal_n = 0
        for rd in rule_results.values():
            if 'positive' in rd and 'negative' in rd:
                causal_n += 1
                if rd['positive'] and rd['negative']:
                    causal_ok += 1

        results[agent_name] = {
            'positive_acc': pos_correct / max(1, pos_total),
            'negative_acc': neg_correct / max(1, neg_total),
            'causal_acc': causal_ok / max(1, causal_n),
            'positive_n': pos_total,
            'negative_n': neg_total,
            'causal_n': causal_n,
        }

    env.prev_action = None
    return results
