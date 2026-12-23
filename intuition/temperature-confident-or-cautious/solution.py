import numpy as np

def chances(scores, temperature):
    # scores: one number per word, higher = more likely
    # temperature: how bold to be (1 = the model as it is)
    # return one chance per word
    scores = np.array(scores, dtype=float)
    s = scores - scores.max()
    s = np.exp(s / temperature)
    s = s / s.sum()
    return s
