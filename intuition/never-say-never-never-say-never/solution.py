import numpy as np

def next_chances(counts):
    # counts[i]: how often letter i came after a "t" in training
    # letters, in order: a, e, h, i, o, u
    # return one chance per letter
    counts = np.array(counts, dtype=float)
    return (counts + 1)/ (counts + 1).sum()
