import numpy as np

def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    return np.dot(arrow, direction) / np.linalg.norm(direction)
