import numpy as np

def keep_dims(points, labels):
    # points: the known coins, one row each, 300 scanner readings across (a numpy array)
    # labels: each coin's kind, 1 for fake and 0 for real (a numpy array)
    # return the readings to keep: a list of column numbers, e.g. [3, 41, 97]
    Xc = points - points.mean(axis=0, keepdims=True)
    yc = np.array(labels, dtype=float) - np.array(labels, dtype=float).mean()

    num = Xc.T @ yc
    denom = np.sqrt(np.sum(Xc ** 2, axis=0)) * np.sqrt(np.sum(yc ** 2))
    scores = num / denom
    k = 3
    top_k_idx = np.argsort(scores)[::-1][:k]
    return top_k_idx
