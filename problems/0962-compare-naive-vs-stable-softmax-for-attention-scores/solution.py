import numpy as np

def naive_softmax(x):
    x = np.exp(x)
    return x / x.sum(axis=-1, keepdims=True)

def stable_softmax(x):
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)

def compare_softmax(scores: list) -> dict:
    """Compare naive and numerically stable softmax."""
    scores = np.array(scores, dtype=float)
    naive_s = naive_softmax(scores)
    stable_s = stable_softmax(scores)
    if np.any(np.isnan(naive_s)):
        naive_s = np.ones_like(naive_s) * np.nan
    return {
        "naive": naive_s.round(6).tolist(),
        "stable": stable_s.round(6).tolist(),
        "max_abs_diff": float(np.abs(naive_s - stable_s).max().round(6)),
    }
