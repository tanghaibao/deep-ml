import math
import numpy as np

def surprise(heads, flips):
    # heads: how many of the flips came up heads
    # flips: how many times the coin was flipped
    # return 1 if a fair coin would do this easily, near 0 if it's very surprising
    p = math.comb(flips, heads) * (0.5 ** heads) * (0.5 ** (flips - heads))
    total = 0
    for i in range(flips + 1):
        pi = math.comb(flips, i) * (0.5 ** i) * (0.5 ** (flips - i))
        if pi <= p:
            total += pi
    return total
