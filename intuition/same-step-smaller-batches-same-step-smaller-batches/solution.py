import numpy as np

def big_batch_slope(batch_slopes, batch_sizes):
    # batch_slopes: each small batch's AVERAGE slope over its photos
    # batch_sizes: how many photos were in each small batch
    # return the slope one big batch of all those photos would give
    batch_slopes = np.array(batch_slopes, dtype=float)
    batch_sizes = np.array(batch_sizes, dtype=float)
    batch_sizes /= batch_sizes.sum()
    return (batch_slopes * batch_sizes).sum()
