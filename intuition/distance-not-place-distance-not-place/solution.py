import math
import numpy as np

def tag(vector, position):
    # vector: a query or a key, [x, y]
    # position: where its word sits in the sentence, 0, 1, 2, ...
    # return the vector with the position worked in
    theta = position
    A = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    return A @ np.array(vector, dtype=float)