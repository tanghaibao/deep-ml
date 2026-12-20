import numpy as np

def main_direction(points):
    # points: [x, y] for each town
    # return the road's direction [dx, dy], length 1, that keeps
    # the towns most spread out once each moves onto the road
    # (either sign is fine)
    d = np.array(points, dtype=float)
    d -= d.mean(axis=0)
    _, s, vh = np.linalg.svd(d, full_matrices=False)
    return vh[0]