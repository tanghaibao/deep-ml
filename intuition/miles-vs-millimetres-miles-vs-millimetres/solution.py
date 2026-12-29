import numpy as np

def rescale(known, listings):
    # known: the houses on the books, one row each: [price, rooms, km to the station] (a numpy array)
    # listings: this week's new listings, the same three columns (a numpy array)
    # return known, listings: both tables, rescaled so every column counts fairly
    known = np.array(known, dtype=float)
    mu = known.mean(axis=0, keepdims=True)
    st = known.std(axis=0, keepdims=True)
    listings = np.array(listings, dtype=float)
    return (known - mu) / st, (listings - mu) / st
