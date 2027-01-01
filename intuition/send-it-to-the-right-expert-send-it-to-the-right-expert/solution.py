import numpy as np

def route(scores, capacity, max_visits=2):
    """Return one row per word: its weight for each expert, 0 if not visited, summing to 1.

    Each word visits 1 to max_visits experts; each expert takes at most `capacity` words.
    """
    scores = np.asarray(scores, dtype=float)
    m, n = scores.shape
    if m > n * capacity:
        raise ValueError("not enough room for every word")

    # Best scores first. Pass 1 gives every word one expert, pass 2 adds a second.
    visits = np.zeros((m, n), dtype=bool)
    order = np.argsort(-scores, axis=None)
    for limit in range(1, max_visits + 1):
        for k in order:
            i, j = divmod(k, n)
            if not visits[i, j] and visits[i].sum() < limit and visits[:, j].sum() < capacity:
                visits[i, j] = True

    # Softmax across the experts each word visits.
    masked = np.where(visits, scores, -np.inf)
    weights = np.exp(masked - masked.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)