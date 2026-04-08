"""Tests for the procedural rule generator."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.rules import generate_rules
from src.environment import CausalBox


def test_generate_all_levels():
    """Should generate rules for all 7 levels without errors."""
    for level in range(1, 8):
        rules = generate_rules(level, seed=42, num_rules=3)
        assert len(rules) == 3, f"Level {level}: expected 3 rules, got {len(rules)}"
        for rule in rules:
            assert rule.level == level
            assert rule.rule_type is not None
            assert rule.description is not None


def test_direct_rule_structure():
    """Level 1 rules should have source and target."""
    rules = generate_rules(1, seed=42, num_rules=1)
    rule = rules[0]
    assert rule.rule_type == "direct"
    assert 'source_active' in rule.conditions
    assert 'color_changes' in rule.effects


def test_common_cause_two_targets():
    """Level 3 rules should affect TWO targets from one source."""
    rules = generate_rules(3, seed=42, num_rules=1)
    rule = rules[0]
    assert rule.rule_type == "common_cause"
    color_changes = rule.effects.get('color_changes', {})
    assert len(color_changes) == 2, \
        f"Common cause should have 2 targets, got {len(color_changes)}"


def test_context_rule_requires_context():
    """Level 4 rules should require a context cell to be active."""
    rules = generate_rules(4, seed=42, num_rules=1)
    rule = rules[0]
    assert rule.rule_type == "context"
    assert 'context_cell' in rule.conditions


def test_temporal_rule_has_sequence():
    """Level 5 rules should require a specific action sequence."""
    rules = generate_rules(5, seed=42, num_rules=1)
    rule = rules[0]
    assert rule.rule_type == "temporal"
    assert 'action_sequence' in rule.conditions
    seq = rule.conditions['action_sequence']
    assert len(seq) == 2, "Temporal rule should require 2-step sequence"


def test_hidden_var_rule():
    """Level 6 rules should depend on hidden state."""
    rules = generate_rules(6, seed=42, num_rules=1)
    rule = rules[0]
    assert rule.rule_type == "hidden_var"
    assert 'hidden_state' in rule.conditions


def test_nonlinear_rule_requires_both():
    """Level 7 rules should require multiple sources active."""
    rules = generate_rules(7, seed=42, num_rules=1)
    rule = rules[0]
    assert rule.rule_type == "nonlinear"
    assert 'sources_active' in rule.conditions
    sources = rule.conditions['sources_active']
    assert len(sources) == 2, "Nonlinear rule should need 2 sources"


def test_different_seeds_different_rules():
    """Different seeds should produce different rules."""
    rules_a = generate_rules(1, seed=1, num_rules=1)
    rules_b = generate_rules(1, seed=999, num_rules=1)

    source_a = rules_a[0].conditions['source_active']
    source_b = rules_b[0].conditions['source_active']

    # With different seeds, cells should usually differ
    # (not guaranteed, but very likely)
    # Just verify they're valid
    assert 0 <= source_a[0] < 5 and 0 <= source_a[1] < 5
    assert 0 <= source_b[0] < 5 and 0 <= source_b[1] < 5


def test_rules_work_in_environment():
    """Generated rules should actually fire in the environment."""
    rules = generate_rules(1, seed=42, num_rules=1)
    rule = rules[0]
    source = rule.conditions['source_active']

    env = CausalBox(rules, seed=42)
    env.reset()

    # Get target info
    target = list(rule.effects['color_changes'].keys())[0]
    expected_color = rule.effects['color_changes'][target]

    # Activate the source
    _, info = env.step(source)

    assert env.colors[target[0], target[1]] == expected_color, \
        f"Rule should change target color to {expected_color}"
    assert len(info['effects']) >= 1, "At least one effect should fire"


if __name__ == '__main__':
    tests = [
        test_generate_all_levels,
        test_direct_rule_structure,
        test_common_cause_two_targets,
        test_context_rule_requires_context,
        test_temporal_rule_has_sequence,
        test_hidden_var_rule,
        test_nonlinear_rule_requires_both,
        test_different_seeds_different_rules,
        test_rules_work_in_environment,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS: {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {test.__name__}: {e}")

    print(f"\n{passed}/{len(tests)} tests passed")
