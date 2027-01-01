import numpy as np

def twin_loss(similarities, twin, temperature):
    # similarities: how alike this crop is to each crop in the batch (-1 to 1)
    # twin: the index of the other crop of the same photo
    # temperature: how sharply to pick (small = sharp)
    # return one number: lower = it picks out its twin better
    similarities = np.array(similarities, dtype=float)
    p = np.exp(similarities / temperature)
    p /= p.sum()
    return -np.log(p[twin])
