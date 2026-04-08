"""Tests for all three agents."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.environment import CausalBox, CausalRule
from src.rules import generate_rules
from src.agents.c1c2_agent import C1C2Agent
from src.agents.uniform_agent import UniformAgent
from src.agents.llm_baseline import LLMBaseline


def _make_simple_env():
    """Create a simple environment with one direct rule for testing."""
    rule = CausalRule(
        rule_type="direct",
        level=1,
        conditions={'source_active': (2, 2)},
        effects={'color_changes': {(4, 4): 3}},  # (4,4) turns green
        description="Cell (4,4) turned green."
    )
    return CausalBox([rule], seed=42)


# ---- C1/C2 Agent Tests ----

def test_c1c2_predict_returns_correct_shape():
    """C1/C2 agent prediction should match state dimensionality."""
    agent = C1C2Agent()
    state = np.random.randn(175).astype(np.float32)
    pred = agent.predict(state, action=0)
    assert pred.shape == (175,), f"Expected (175,), got {pred.shape}"


def test_c1c2_select_action_in_range():
    """Action selection should return valid action index."""
    agent = C1C2Agent()
    for _ in range(20):
        action = agent.select_action()
        assert 0 <= action < 25, f"Action {action} out of range"


def test_c1c2_learn_updates_stats():
    """Learning should update the agent's tracking statistics."""
    agent = C1C2Agent()
    state = np.random.randn(175).astype(np.float32)
    next_state = np.random.randn(175).astype(np.float32)

    agent.learn(state, 0, next_state)

    assert agent.total_updates == 1
    assert len(agent.error_buffer) == 1
    assert len(agent.log) == 1


def test_c1c2_mastered_skips_update():
    """When prediction error is near zero, C1/C2 should skip the update."""
    agent = C1C2Agent(delta_threshold=0.01)
    state = np.zeros(175, dtype=np.float32)

    # Predict on zero state -- prediction will be close to zero
    # After many identical examples, delta should drop
    for _ in range(50):
        agent.learn(state, 0, state)  # Same state -> delta should decrease

    # At least some should be mastered
    assert agent.mastered_count > 0, "Should have mastered at least some examples"


def test_c1c2_curiosity_scores_update():
    """Curiosity scores should change based on prediction errors."""
    agent = C1C2Agent()
    initial_scores = agent.curiosity_scores.copy()

    state = np.random.randn(175).astype(np.float32)
    next_state = np.random.randn(175).astype(np.float32)

    # Learn on action 5 multiple times
    for _ in range(10):
        agent.learn(state, 5, next_state)

    # Curiosity for action 5 should have changed
    assert agent.curiosity_scores[5] != initial_scores[5], \
        "Curiosity score should update after learning"


def test_c1c2_get_stats():
    """Stats should return all expected fields."""
    agent = C1C2Agent()
    stats = agent.get_stats()

    expected_keys = ['total_updates', 'mastered_count', 'mastered_fraction',
                     'c1_expansions', 'c2_updates', 'mean_delta',
                     'curiosity_entropy']
    for key in expected_keys:
        assert key in stats, f"Missing stat: {key}"


# ---- Uniform Agent Tests ----

def test_uniform_predict_returns_correct_shape():
    """Uniform agent prediction should match state dimensionality."""
    agent = UniformAgent()
    state = np.random.randn(175).astype(np.float32)
    pred = agent.predict(state, action=0)
    assert pred.shape == (175,), f"Expected (175,), got {pred.shape}"


def test_uniform_learn_always_updates():
    """Uniform agent should learn from every example (no mastery gating)."""
    agent = UniformAgent()
    state = np.zeros(175, dtype=np.float32)

    for _ in range(20):
        agent.learn(state, 0, state)

    # Should have updated on every example
    assert agent.total_updates == 20


# ---- LLM Baseline Tests ----

def test_llm_parses_text_log():
    """LLM baseline should parse action-effect pairs from text."""
    llm = LLMBaseline()
    log = (
        "Step 1: Activated cell (2,2). Cell (4,4) turned green.\n"
        "Step 2: Activated cell (0,0). Nothing changed.\n"
        "Step 3: Activated cell (2,2). Cell (4,4) turned green.\n"
    )
    llm.train_from_log(log)

    assert llm.trained
    # Action 12 = (2,2) -> should have seen it twice
    action_2_2 = 2 * 5 + 2
    assert llm.action_counts[action_2_2] == 2


def test_llm_predict_from_log():
    """LLM baseline should predict effects based on observed co-occurrences."""
    llm = LLMBaseline()
    log = (
        "Step 1: Activated cell (2,2). Cell (4,4) turned green.\n"
        "Step 2: Activated cell (2,2). Cell (4,4) turned green.\n"
        "Step 3: Activated cell (2,2). Cell (4,4) turned green.\n"
    )

    state = np.zeros(175, dtype=np.float32)
    predicted, confidence = llm.predict_from_log(log, (2, 2), state)

    assert predicted.shape == (175,)
    assert confidence > 0, "Should have non-zero confidence after observations"


def test_llm_no_prediction_for_unseen_action():
    """LLM should default to current state for unseen actions."""
    llm = LLMBaseline()
    log = "Step 1: Activated cell (2,2). Cell (4,4) turned green.\n"

    state = np.ones(175, dtype=np.float32) * 0.5
    predicted, confidence = llm.predict_from_log(log, (0, 0), state)

    # For an unseen action (0,0), prediction should be close to current state
    assert np.allclose(predicted, state, atol=0.01), \
        "Unseen action should predict no change"


# ---- Integration Test ----

def test_agents_run_in_environment():
    """All three agents should run in the environment without errors."""
    env = _make_simple_env()
    env.reset()

    # C1/C2
    c1c2 = C1C2Agent()
    for _ in range(20):
        state = env._get_observation()
        action = c1c2.select_action()
        row, col = action // 5, action % 5
        next_obs, _ = env.step((row, col))
        c1c2.learn(state, action, next_obs)

    # Uniform
    env.reset()
    uniform = UniformAgent()
    for _ in range(20):
        state = env._get_observation()
        action = uniform.select_action()
        row, col = action // 5, action % 5
        next_obs, _ = env.step((row, col))
        uniform.learn(state, action, next_obs)

    # LLM
    llm = LLMBaseline()
    text_log = env.get_text_log()
    llm.train_from_log(text_log)

    # All agents should be able to predict
    state = env._get_observation()
    pred_c1c2 = c1c2.predict(state, 0)
    pred_uniform = uniform.predict(state, 0)
    pred_llm = llm.predict(state, 0)

    assert pred_c1c2.shape == (175,)
    assert pred_uniform.shape == (175,)
    assert pred_llm.shape == (175,)

    print("    All three agents ran successfully in environment")


if __name__ == '__main__':
    tests = [
        test_c1c2_predict_returns_correct_shape,
        test_c1c2_select_action_in_range,
        test_c1c2_learn_updates_stats,
        test_c1c2_mastered_skips_update,
        test_c1c2_curiosity_scores_update,
        test_c1c2_get_stats,
        test_uniform_predict_returns_correct_shape,
        test_uniform_learn_always_updates,
        test_llm_parses_text_log,
        test_llm_predict_from_log,
        test_llm_no_prediction_for_unseen_action,
        test_agents_run_in_environment,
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
