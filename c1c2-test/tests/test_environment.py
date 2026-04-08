"""Tests for the CausalBox environment."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.environment import CausalBox, CausalRule


def test_grid_initialization():
    """Environment should initialize with correct dimensions."""
    rules = []
    env = CausalBox(rules, seed=42)
    obs = env.reset()

    # 5x5 grid, 7 features per cell (6 color one-hot + 1 state) = 175
    assert obs.shape == (175,), f"Expected shape (175,), got {obs.shape}"
    assert obs.dtype == np.float32


def test_toggle_action():
    """Activating a cell should toggle its state."""
    rules = []
    env = CausalBox(rules, seed=42)
    env.reset()

    # All states start at 0
    assert env.states[2, 3] == 0

    # Activate cell (2,3)
    env.step((2, 3))
    assert env.states[2, 3] == 1, "Cell should be active after toggle"

    # Toggle again
    env.step((2, 3))
    assert env.states[2, 3] == 0, "Cell should be inactive after second toggle"


def test_direct_rule_fires():
    """A direct rule should change target's color when source is activated."""
    rule = CausalRule(
        rule_type="direct",
        level=1,
        conditions={'source_active': (1, 1)},
        effects={'color_changes': {(3, 3): 2}},  # Turn (3,3) blue
        description="Cell (3,3) turned blue."
    )
    env = CausalBox([rule], seed=42)
    env.reset()

    # Record color before
    color_before = env.colors[3, 3]

    # Activate source cell (1,1)
    obs, info = env.step((1, 1))

    # Rule should have fired
    assert env.colors[3, 3] == 2, f"Expected color 2 (blue), got {env.colors[3, 3]}"
    assert len(info['effects']) == 1


def test_no_spurious_effects():
    """Activating a cell that isn't a rule source should not trigger effects."""
    rule = CausalRule(
        rule_type="direct",
        level=1,
        conditions={'source_active': (1, 1)},
        effects={'color_changes': {(3, 3): 2}},
        description="Cell (3,3) turned blue."
    )
    env = CausalBox([rule], seed=42)
    env.reset()

    color_before = env.colors[3, 3]

    # Activate a DIFFERENT cell
    obs, info = env.step((0, 0))
    assert len(info['effects']) == 0, "No rule should fire for wrong source"


def test_observation_format():
    """Observation should correctly encode colors and states."""
    rules = []
    env = CausalBox(rules, seed=42)
    env.reset()

    obs = env._get_observation()

    # Check that each cell has a valid one-hot color encoding
    for r in range(5):
        for c in range(5):
            base_idx = (r * 5 + c) * 7
            color_slice = obs[base_idx:base_idx + 6]
            # Should be one-hot
            assert np.sum(color_slice) == 1.0, f"Color at ({r},{c}) not one-hot"
            # State should be 0 initially
            assert obs[base_idx + 6] == 0.0, f"State at ({r},{c}) should be 0"


def test_copy_preserves_state():
    """Environment copy should preserve grid state."""
    rule = CausalRule(
        rule_type="direct",
        level=1,
        conditions={'source_active': (0, 0)},
        effects={'color_changes': {(4, 4): 3}},
        description="Cell (4,4) turned green."
    )
    env = CausalBox([rule], seed=42)
    env.reset()

    # Make some changes
    env.step((2, 2))

    # Copy
    env_copy = env.copy()

    # States should match
    assert np.array_equal(env.colors, env_copy.colors)
    assert np.array_equal(env.states, env_copy.states)

    # Changes to copy shouldn't affect original
    env_copy.step((0, 0))
    # States must differ: (0,0) was toggled in copy but not original
    assert not np.array_equal(env.states, env_copy.states), \
        "Copy should be independent (states should differ after step)"


def test_text_log_generation():
    """Text log should record all actions and effects."""
    rule = CausalRule(
        rule_type="direct",
        level=1,
        conditions={'source_active': (1, 1)},
        effects={'color_changes': {(3, 3): 2}},
        description="Cell (3,3) turned blue."
    )
    env = CausalBox([rule], seed=42)
    env.reset()

    env.step((0, 0))  # No effect
    env.step((1, 1))  # Should trigger rule

    log = env.get_text_log()
    lines = log.strip().split('\n')

    assert len(lines) == 2
    assert "Nothing changed" in lines[0]
    assert "turned blue" in lines[1]


def test_history_tracking():
    """History should track all steps."""
    rules = []
    env = CausalBox(rules, seed=42)
    env.reset()

    env.step((0, 0))
    env.step((1, 1))
    env.step((2, 2))

    assert len(env.history) == 3
    assert env.history[0]['action'] == (0, 0)
    assert env.history[2]['action'] == (2, 2)


if __name__ == '__main__':
    tests = [
        test_grid_initialization,
        test_toggle_action,
        test_direct_rule_fires,
        test_no_spurious_effects,
        test_observation_format,
        test_copy_preserves_state,
        test_text_log_generation,
        test_history_tracking,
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
