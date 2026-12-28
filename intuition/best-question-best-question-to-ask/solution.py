import math
import numpy as np
from collections import Counter

def entropy(t):
    t = np.array(list(t.values()), dtype=float)
    t /= t.sum()
    return -sum(c * math.log2(c) if c else 0 for c in t)

def split_score(left, right):
    # left, right: the labels ("toxic" or "safe") on each side
    # return how many yes/no questions the split saved, on average
    cl = Counter(left)
    cr = Counter(right)
    n = len(left) + len(right)
    after = (len(left) * entropy(cl) + len(right) * entropy(cr)) / n
    return entropy(cl + cr) - after
