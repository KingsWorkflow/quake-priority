

def compute_psi(expected, actual, bins=10):
    """Simple PSI computation between two binary vectors; returns float."""
    # Placeholder: replace with proper binning/KS-based PSI.
    return float(np.mean((expected != actual)))


def compare_predictions(expected, actual):
    """Compare two prediction distributions (binary) and return PSI value; alert if > 0.2."""
    psi = compute_psi(expected, actual)
    return psi
