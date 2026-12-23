from bisect import bisect
import numpy as np

def pick(chances, roll):
    # chances: how often each outcome comes up, adding up to 1
    # roll: a fair random number, 0 <= roll < 1
    # return the outcome (an index) this roll gives
    c = np.array(chances).cumsum()
    return bisect(c, roll)
