"""
Error structure analyzer.

Runs statistical tests on prediction errors to detect whether
the world model's vocabulary is insufficient (structured errors)
or just needs more training (random errors).

Tests:
1. Ljung-Box: temporal autocorrelation in errors
2. Kruskal-Wallis (by prev cell): errors cluster by previous action
3. Kruskal-Wallis (by current cell): errors cluster by current cell
4. Variance ratio: regime change detection

Produces a structured report dict AND a human-readable summary
that the LLM reasoner can consume directly.
"""

import numpy as np
from scipy import stats
from collections import defaultdict


class ErrorAnalyzer:
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.errors = []           # full history of error records
        self.error_binary = []     # 1 = wrong, 0 = right

    def record(self, step: int, cell: int, predicted_right: bool,
               prev_cell: int = None, changed_cells: set = None):
        """Record one prediction outcome."""
        self.errors.append({
            'step': step,
            'cell': cell,
            'correct': predicted_right,
            'prev_cell': prev_cell,
            'changed': changed_cells or set(),
        })
        self.error_binary.append(0 if predicted_right else 1)

    def analyze(self) -> dict:
        """
        Run all statistical tests on ALL accumulated errors.

        Design note: we used to use a sliding window of the last N errors,
        but that windowed approach fails when the causal rule fires rarely
        (e.g. 11 times in 800 steps). The Kruskal test needs ALL errors
        visible at once to detect sparse clustering by previous action.
        """
        recent = self.errors
        recent_binary = self.error_binary

        if len(recent) < 20:
            return {'sufficient_data': False}

        result = {'sufficient_data': True, 'n': len(recent)}

        # Overall error rate
        error_rate = sum(recent_binary) / len(recent_binary)
        result['error_rate'] = error_rate

        # Test 1: Ljung-Box autocorrelation
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            if np.std(recent_binary) > 0:
                lb = acorr_ljungbox(recent_binary, lags=[1, 2, 3], return_df=True)
                lb_pmin = float(lb['lb_pvalue'].min())
                result['ljung_box_p'] = lb_pmin
                result['ljung_box_fires'] = lb_pmin < 0.05
            else:
                result['ljung_box_p'] = 1.0
                result['ljung_box_fires'] = False
        except Exception:
            result['ljung_box_p'] = 1.0
            result['ljung_box_fires'] = False

        # Test 2: Kruskal — errors grouped by previous action
        prev_groups = defaultdict(list)
        for e in recent:
            if e['prev_cell'] is not None:
                prev_groups[e['prev_cell']].append(0 if e['correct'] else 1)

        valid_groups = [g for g in prev_groups.values() if len(g) >= 3]
        if len(valid_groups) >= 2 and any(np.std(g) > 0 for g in valid_groups):
            try:
                kr = stats.kruskal(*valid_groups)
                result['kruskal_p'] = float(kr.pvalue)
                result['kruskal_fires'] = kr.pvalue < 0.05
            except Exception:
                result['kruskal_p'] = 1.0
                result['kruskal_fires'] = False
        else:
            result['kruskal_p'] = 1.0
            result['kruskal_fires'] = False

        # Test 3: Kruskal — errors grouped by current cell
        cell_groups = defaultdict(list)
        for e in recent:
            cell_groups[e['cell']].append(0 if e['correct'] else 1)

        valid_cell_groups = [g for g in cell_groups.values() if len(g) >= 3]
        if len(valid_cell_groups) >= 2 and any(np.std(g) > 0 for g in valid_cell_groups):
            try:
                kr_cell = stats.kruskal(*valid_cell_groups)
                result['kruskal_cell_p'] = float(kr_cell.pvalue)
                result['kruskal_cell_fires'] = kr_cell.pvalue < 0.05
            except Exception:
                result['kruskal_cell_p'] = 1.0
                result['kruskal_cell_fires'] = False
        else:
            result['kruskal_cell_p'] = 1.0
            result['kruskal_cell_fires'] = False

        # Test 4: Variance ratio (early vs late errors)
        mid = len(recent_binary) // 2
        var_early = np.var(recent_binary[:mid]) if mid > 0 else 0
        var_late = np.var(recent_binary[mid:]) if mid > 0 else 0
        result['variance_ratio'] = float(var_late / (var_early + 1e-10))
        result['variance_fires'] = result['variance_ratio'] > 2.0

        # Aggregate flag
        result['any_structure'] = any([
            result.get('ljung_box_fires', False),
            result.get('kruskal_fires', False),
            result.get('kruskal_cell_fires', False),
            result.get('variance_fires', False),
        ])

        result['summary'] = self._make_summary(result)
        return result

    def _make_summary(self, result: dict) -> str:
        """
        Generate human-readable error report for LLM consumption.

        IMPORTANT: Always shows ALL test p-values (firing or not) so the LLM
        can see near-misses and compare signals. Interpretations are kept
        neutral — the summary states facts and leaves causal attribution
        to the LLM.
        """
        lines = []
        lines.append(f"Error Analysis Report ({result['n']} recent predictions)")
        lines.append(f"Overall error rate: {result['error_rate']:.1%}")
        lines.append("")
        lines.append("Statistical tests (p < 0.05 = FIRES):")

        # All four tests, always printed with p-values
        lb_p = result.get('ljung_box_p', 1.0)
        lb_mark = "FIRES" if result.get('ljung_box_fires') else "random"
        lines.append(f"  [1] Ljung-Box autocorrelation:       p={lb_p:.4f}  [{lb_mark}]")
        lines.append(f"      -> Tests if consecutive errors correlate in time")

        kr_p = result.get('kruskal_p', 1.0)
        kr_mark = "FIRES" if result.get('kruskal_fires') else "random"
        lines.append(f"  [2] Kruskal by PREVIOUS action:      p={kr_p:.4f}  [{kr_mark}]")
        lines.append(f"      -> Tests if errors depend on what was activated LAST step")
        lines.append(f"      -> If fires: suggests SEQUENTIAL structure (needs prev-action memory)")

        krc_p = result.get('kruskal_cell_p', 1.0)
        krc_mark = "FIRES" if result.get('kruskal_cell_fires') else "random"
        lines.append(f"  [3] Kruskal by CURRENT cell:         p={krc_p:.4f}  [{krc_mark}]")
        lines.append(f"      -> Tests if errors depend on WHICH cell is being activated")
        lines.append(f"      -> Ambiguous: can fire for sequential OR context-dependent rules")

        vr = result.get('variance_ratio', 1.0)
        vr_mark = "FIRES" if result.get('variance_fires') else "stable"
        lines.append(f"  [4] Variance ratio (late/early):     {vr:.2f}     [{vr_mark}]")
        lines.append(f"      -> Tests if recent errors are more variable than earlier ones")
        lines.append(f"      -> If fires: could mean regime change OR new rule firing")

        lines.append("")

        # Overall verdict
        if result.get('any_structure'):
            firing = []
            if result.get('ljung_box_fires'):
                firing.append("Ljung-Box (autocorrelation)")
            if result.get('kruskal_fires'):
                firing.append("Kruskal-by-prev (sequential)")
            if result.get('kruskal_cell_fires'):
                firing.append("Kruskal-by-cell (ambiguous)")
            if result.get('variance_fires'):
                firing.append("variance-ratio (regime change)")
            lines.append(f"VERDICT: STRUCTURED errors. Firing tests: {', '.join(firing)}")
            lines.append(f"  -> Vocabulary may be insufficient. Consider expansion.")
        else:
            lines.append("VERDICT: RANDOM errors, no structure detected.")
            lines.append(f"  -> Current vocabulary appears sufficient.")

        return "\n".join(lines)
