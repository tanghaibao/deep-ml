import numpy as np

def safety(points, labels, line):
    # points: [x, y] for each animal
    # labels: +1 for a sheep, -1 for a goat
    # line: [w1, w2, b], the fence w1*x + w2*y + b = 0 (positive side = sheep)
    # return how safely the fence separates them, negative if any are on the wrong side
    n = len(points)
    points = np.array(points, dtype=float)
    w = np.array(line)[:2]
    b = line[-1]
    dist = (points @ w + b) / np.linalg.norm(w)
    return float((np.array(labels) * dist).min())


