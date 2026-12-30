import numpy as np

def careful_slope(xs, ys, caution):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # caution >= 0: how much to distrust a slope built on little evidence
    # return the slope of the line y = slope * x
    if not xs:
        return 0
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    return np.dot(xs, ys) / (np.dot(xs, xs) + caution)
