import numpy as np

def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    xs -= xs.mean()
    ys -= ys.mean()
    return np.dot(xs, ys) / (np.linalg.norm(xs) * np.linalg.norm(ys))
