import math
import numpy as np

def position_tag(position, length):
    # position: where the word is (0 = the first word)
    # length: how many words the sentence has
    # return a list of numbers (at most 16) to add to that word
    d = 16
    r = np.arange(d / 2, dtype=float)
    pos = position / 10000 ** (2 * r / d)
    res = np.zeros(d)
    res[::2] = np.sin(pos)
    res[1::2] = np.cos(pos)
    return res