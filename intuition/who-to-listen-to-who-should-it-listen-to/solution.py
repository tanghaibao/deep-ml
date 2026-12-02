import numpy as np

def listen(query, keys):
    # query: what "it" is looking for, [animal, place]
    # keys: one row per word, what each word is, [animal, place]
    # return one share per word: how much "it" listens to it
    query = np.array(query, dtype=float)
    keys = np.array(keys, dtype=float)
    res = np.exp(keys @ query)
    return res / res.sum()
