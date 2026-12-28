import numpy as np

def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    xs = np.array(xs)
    ys = np.array(ys)
    return np.dot(xs, ys) / np.dot(xs, xs)
