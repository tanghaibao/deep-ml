import numpy as np

def soft_targets(scores):
    # scores: the teacher's score for [cat, fox, dog, truck] (a numpy array); higher means more likely
    # return the shares the student learns from, one per class, adding up to 1
    T = 4
    p = np.exp(scores / T)
    p /= p.sum()
    return p
