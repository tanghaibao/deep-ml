import math
import numpy as np

def chances(scores):
    # scores: one number per option, can be huge or very negative
    # return one chance per option, adding up to 1
    scores = np.array(scores)
    s = scores - scores.max()
    s = np.exp(s)
    s /= s.sum()
    return s