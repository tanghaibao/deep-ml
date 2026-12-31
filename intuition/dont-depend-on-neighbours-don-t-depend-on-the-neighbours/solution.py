import numpy as np

def normalize(batch):
    # batch: a list of examples, each a list of one layer's outputs
    # return the batch rescaled to a standard size, same shape
    batch = np.array(batch, dtype=float)
    return (batch - batch.mean(axis=-1, keepdims=True)) / (batch.std(axis=-1, keepdims=True) + 1e-9)
