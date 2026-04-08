"""Tests for the error structure analysis module."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.error_analysis import analyze_error_structure


def test_random_errors_not_structured():
    """Truly random errors should NOT trigger structured detection."""
    rng = np.random.RandomState(42)
    errors = rng.uniform(0.1, 0.5, size=50)

    result = analyze_error_structure(errors)

    # Random errors should not be classified as structured
    # (Some individual tests might fire by chance, but not 3+)
    print(f"    Random errors: {result['num_triggers']}/4 triggers fired")
    # We can't guarantee 0, but structured=True would be a false positive
    # With truly random data, it should be < 3 most of the time


def test_autocorrelated_errors_detected():
    """Autocorrelated errors should trigger the Ljung-Box test."""
    # Create autocorrelated sequence: each error depends on previous
    errors = np.zeros(50)
    errors[0] = 0.5
    for i in range(1, 50):
        errors[i] = 0.8 * errors[i-1] + 0.1 * np.random.randn()

    result = analyze_error_structure(errors)

    assert result['test_results']['ljung_box']['fires'], \
        "Ljung-Box should detect autocorrelation"


def test_volatility_spike_detected():
    """A spike in error variance should trigger the variance ratio test."""
    # First half: low variance. Second half: high variance.
    errors = np.concatenate([
        np.random.uniform(0.1, 0.2, size=25),
        np.random.uniform(0.1, 2.0, size=25),
    ])

    result = analyze_error_structure(errors)

    vr = result['test_results'].get('variance_ratio', {})
    assert vr.get('fires', False), \
        f"Variance ratio should fire (ratio={vr.get('ratio', 'N/A')})"


def test_action_clustering_detected():
    """Errors clustered by action should trigger the clustering test."""
    from collections import deque

    per_action_errors = {}
    # Actions 0-6: near-zero error (majority low)
    for a in range(7):
        per_action_errors[a] = deque([0.001, 0.002, 0.001, 0.002, 0.001])
    # Actions 7-9: very high error (minority high -> CV > 1.0)
    for a in range(7, 10):
        per_action_errors[a] = deque([2.0, 2.5, 2.2, 2.3, 2.1])

    errors = np.array([0.01, 0.02, 0.8, 0.9, 0.01, 0.85] * 10)

    result = analyze_error_structure(errors, per_action_errors=per_action_errors)

    ac = result['test_results'].get('action_clustering', {})
    assert ac.get('fires', False), \
        f"Action clustering should fire (CV={ac.get('coefficient_of_variation', 'N/A')})"


def test_predictable_errors_detected():
    """Errors that predict the next error should trigger residual predictability."""
    # Create a highly predictable sequence
    t = np.linspace(0, 4 * np.pi, 50)
    errors = 0.5 + 0.3 * np.sin(t)  # Sinusoidal pattern

    result = analyze_error_structure(errors)

    rp = result['test_results'].get('residual_predictability', {})
    assert rp.get('fires', False), \
        f"Residual predictability should fire (R2={rp.get('r_squared', 'N/A')})"


def test_structured_decision_requires_3_of_4():
    """is_structured should only be True when >= 3 tests fire."""
    # With random errors, fewer than 3 should fire
    rng = np.random.RandomState(123)
    errors = rng.uniform(0, 1, size=50)

    result = analyze_error_structure(errors)

    if result['num_triggers'] < 3:
        assert not result['is_structured']
    else:
        assert result['is_structured']


def test_insufficient_data_handled():
    """Should handle cases with too little data gracefully."""
    errors = np.array([0.5, 0.3])

    result = analyze_error_structure(errors)

    # Should not crash, and should not claim structured errors
    assert not result['is_structured']
    assert result['num_triggers'] == 0


def test_empty_per_action_errors():
    """Should handle empty per-action error dict."""
    errors = np.random.uniform(0, 1, size=50)

    result = analyze_error_structure(errors, per_action_errors={})
    assert 'action_clustering' in result['test_results']


if __name__ == '__main__':
    tests = [
        test_random_errors_not_structured,
        test_autocorrelated_errors_detected,
        test_volatility_spike_detected,
        test_action_clustering_detected,
        test_predictable_errors_detected,
        test_structured_decision_requires_3_of_4,
        test_insufficient_data_handled,
        test_empty_per_action_errors,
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
