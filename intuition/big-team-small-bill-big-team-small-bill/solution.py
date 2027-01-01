import numpy as np

def estimate(match, quotes, k):
    # match: how well this house fits each appraiser's area (a numpy array, adding up to 1)
    # quotes: the price each appraiser would give, in $k (a numpy array)
    # k: how many appraisers the budget lets you call
    # return the firm's price for the house, in $k
    match = np.array(match, dtype=float)
    quotes = np.array(quotes, dtype=float)
    best = np.argsort(match)[-k:]
    return (quotes[best] * match[best] / match[best].sum()).sum()
