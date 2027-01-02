import numpy as np

def quantize(weights, group_size):
    # weights: the numbers to store
    # group_size: how many neighbouring weights share one scale
    # a weight is stored as round(weight / scale), a whole number from -127 to 127
    # return the weights rebuilt from storage (stored number * scale)
    weights = np.array(weights)
    res = np.zeros_like(weights)
    for i in range(0, len(weights), group_size):
        scale = np.array(max(abs(w) for w in weights[i: i+group_size]) / 127)
        res[i: i+group_size] = np.round(weights[i: i+group_size] / scale) * scale
    return res