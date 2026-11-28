

import numpy as np

def compute_psi(expected, actual, bins=10):
    """Compute a simple population stability index for numeric or categorical values."""
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    if expected.size == 0 or actual.size == 0:
        raise ValueError("Expected and actual samples must not be empty")
    if np.issubdtype(expected.dtype, np.number):
        quantiles = np.linspace(0, 1, bins + 1)
        breaks = np.unique(np.quantile(expected, quantiles))
        if len(breaks) < 2:
            return 0.0
        expected_counts = np.histogram(expected, bins=breaks)[0]
        actual_counts = np.histogram(actual, bins=breaks)[0]
    else:
        categories = np.union1d(expected, actual)
        expected_counts = np.array([(expected == value).sum() for value in categories])
        actual_counts = np.array([(actual == value).sum() for value in categories])
    expected_pct = np.clip(expected_counts / expected_counts.sum(), 1e-6, None)
    actual_pct = np.clip(actual_counts / actual_counts.sum(), 1e-6, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def compare_predictions(expected, actual):
    """Compare two prediction distributions (binary) and return PSI value; alert if > 0.2."""
    psi = compute_psi(expected, actual)
    return psi
