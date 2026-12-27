import numpy as np
import math

def chance_of_heads(flips, heads, p):
    # flips: how many times the coin is flipped
    # heads: how many heads you want, exactly
    # p: the chance that one flip lands heads, e.g. 0.5 for a fair coin
    # return the chance of exactly that many heads
    return math.comb(flips, heads) * (p ** heads) * ((1 - p) ** (flips - heads))
