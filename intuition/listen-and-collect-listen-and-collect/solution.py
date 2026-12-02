import numpy as np

def softmax(x):
    c = np.exp(x - x.min())
    return c / c.sum()

def attend(query, keys, values):
    # query: what "it" is looking for
    # keys: one row per word, what each word is
    # values: one row per word, what each word says
    # return one row: what "it" collects
    query = np.array(query, dtype=float)
    keys = np.array(keys, dtype=float)
    values = np.array(values, dtype=float)
    c = softmax(keys @ query / np.sqrt(len(query)))
    return c @ values
