import numpy as np
from collections import Counter

def similarity(search, doc):
    # search: what someone typed, doc: a document
    # both count words: [cat, dog, fish]
    # "cat cat fish" -> np.array([2., 0., 1.])
    # Return one number. Higher means more similar.
    return np.dot(search, doc) / (np.linalg.norm(search) * np.linalg.norm(doc))
