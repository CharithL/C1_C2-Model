"""
Statistical tests to distinguish random from structured prediction errors.

This is the NOVEL component -- no published system uses these tests
as online triggers for architecture expansion in neural networks.

Random errors  -> C2 (tune parameters within existing architecture)
Structured errors -> C1 (expand architecture with new primitives)

The 4-test protocol:
1. Ljung-Box: autocorrelation in error sequence
2. Variance Ratio: volatility spike in recent vs baseline errors
3. Action Clustering: errors cluster by action type
4. Residual Predictability: can you predict next error from current error?

Decision: >=3 of 4 tests fire -> structured errors -> C1 expansion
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
    - is_structured: bool (True if >=3 of 4 tests fire)
    - test_results: dict of individual test outcomes
    - trigger_reasons: list of which tests fired
    """
    results = {}
    triggers = []

    # ---- TEST 1: Ljung-Box for autocorrelation ----
    # If errors are autocorrelated, the model is missing temporal dynamics.
    # It's systematically wrong in the same way across consecutive steps.
    if len(errors) >= 20:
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
                'autocorrelation': float(autocorr_1),
                'Q_statistic': float(Q),
                'p_value': float(p_value_lb),
                'fires': bool(p_value_lb < significance)
            }
            if p_value_lb < significance:
                triggers.append('autocorrelated_errors')
        else:
            results['ljung_box'] = {'fires': False, 'reason': 'zero variance'}
    else:
        results['ljung_box'] = {'fires': False, 'reason': 'insufficient data'}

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
                'ratio': float(ratio),
                'fires': bool(ratio > 2.0)
            }
            if ratio > 2.0:
                triggers.append('volatility_spike')
        else:
            results['variance_ratio'] = {'fires': False, 'reason': 'zero baseline variance'}
    else:
        results['variance_ratio'] = {'fires': False, 'reason': 'insufficient data'}

    # ---- TEST 3: Cluster Analysis (errors cluster by action) ----
    # If errors are high for specific actions but low for others,
    # the model is missing a concept specific to those actions.
    if per_action_errors:
        action_means = {}
        for action, errs in per_action_errors.items():
            errs_list = list(errs)
            if len(errs_list) >= 3:
                action_means[action] = np.mean(errs_list)

        if len(action_means) >= 2:
            values = list(action_means.values())
            cv = np.std(values) / (np.mean(values) + 1e-10)

            results['action_clustering'] = {
                'coefficient_of_variation': float(cv),
                'num_actions_analyzed': len(action_means),
                'fires': bool(cv > 1.0)
            }
            if cv > 1.0:
                triggers.append('action_clustered_errors')
        else:
            results['action_clustering'] = {
                'fires': False,
                'reason': 'too few actions with enough data'
            }
    else:
        results['action_clustering'] = {'fires': False, 'reason': 'no per-action data'}

    # ---- TEST 4: Residual Predictability (R^2 of error-on-error) ----
    # If you can predict the NEXT error from the CURRENT error,
    # the errors themselves contain structure the model should capture.
    if len(errors) >= 10 and np.std(errors[:-1]) > 1e-10:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            errors[:-1], errors[1:]
        )
        r_squared = r_value ** 2

        results['residual_predictability'] = {
            'r_squared': float(r_squared),
            'slope': float(slope),
            'p_value': float(p_value),
            'fires': bool(r_squared > 0.1)
        }
        if r_squared > 0.1:
            triggers.append('predictable_errors')
    elif len(errors) >= 10:
        results['residual_predictability'] = {
            'fires': False,
            'reason': 'constant errors (zero variance)'
        }
    else:
        results['residual_predictability'] = {
            'fires': False,
            'reason': 'insufficient data'
        }

    # ---- DECISION: >=3 of 4 tests fire -> structured errors ----
    is_structured = len(triggers) >= 3

    return {
        'is_structured': is_structured,
        'num_triggers': len(triggers),
        'trigger_reasons': triggers,
        'test_results': results
    }
