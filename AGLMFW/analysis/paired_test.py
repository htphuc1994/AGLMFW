"""The paired test over the seeds, shared by every table and figure that marks a significant difference.

Seed s gives both methods the same warm start, so their accuracies are compared pair by pair with the
two-sided Wilcoxon signed-rank test. An accuracy is a number of samples divided by n, stored with six
decimals, so subtracting two of them leaves rounding noise, and a rank test on the decimals would put
equal differences in an arbitrary order. The test therefore runs on the differences in numbers of
samples, which are whole: equal ones are tied and share the average rank, zero ones are dropped, and
the p-value is exact, from all 2^m sign patterns of the m differences left.
"""
import numpy as np
from scipy import stats

N_SAMPLES = {"3sources": 169, "BRCA": 398, "CESC": 124, "COIL20": 1440, "NGs": 500, "NUS": 2400, "ORL": 400,
             "Scene": 2688, "Yale": 165, "ALOI100": 10800}


def paired_p(a, b, dataset: str) -> float:
    """Two-sided p-value for the accuracies a and b of the same seeds; 1.0 if they never differ."""
    x = (np.asarray(a, float) - np.asarray(b, float)) * N_SAMPLES[dataset]
    d = np.rint(x)
    if np.abs(x - d).max() > 0.05:
        raise ValueError(f"{dataset}: the differences are not whole numbers of samples")
    if not d.any():
        return 1.0
    return float(stats.wilcoxon(d, method=stats.PermutationMethod()).pvalue)
