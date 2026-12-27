import numpy as np

def bell_for_sum(dice, sides):
    # dice: how many dice are rolled and added up
    # sides: how many sides each die has, numbered 1 to sides
    # return [centre, width]: the mean of the total and its standard deviation
    d = np.arange(sides, dtype=float) + 1
    mu = np.mean(d)
    v = np.var(d) * dice
    return [mu * dice, np.sqrt(v)]