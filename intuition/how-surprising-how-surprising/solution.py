import math
import numpy as np

def uncertainty(chances):
    # chances: one chance per outcome, adding up to 1
    # return how uncertain the outcome is (0 = you already know)
    chances = np.array(chances, dtype=float)
    return -sum(c * math.log2(c) if c else 0 for c in chances)
