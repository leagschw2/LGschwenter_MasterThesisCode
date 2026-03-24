import numpy as np
from config_cost import USE_FIXED_WEIGHTS, FIXED_W

def compute_w(y_train, method: str) -> float:
    """
    Compute positive-class loss multiplier w, either:
      - fixed global (if USE_FIXED_WEIGHTS=True), or
      - computed from the training labels (recommended), per fold.
    """
    if USE_FIXED_WEIGHTS:
        if method not in FIXED_W:
            raise ValueError(f"Missing FIXED_W for method={method}")
        return float(FIXED_W[method])

    y = np.asarray(y_train, dtype=int)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0:
        raise ValueError("Training split has 0 positives; cannot compute weights.")

    if method == "uniform":
        return 1.0
    if method == "inv_freq":
        return float(n0 / n1)
    if method == "isns":
        return float(np.sqrt(n0 / n1))

    raise ValueError(f"Unknown weight method: {method}")


def make_sample_weight(y_train, w: float):
    y = np.asarray(y_train, dtype=int)
    return np.where(y == 1, float(w), 1.0).astype(float)
