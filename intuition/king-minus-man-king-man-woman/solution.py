import numpy as np

def cos_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def complete(a, b, c, vectors):
    # "a is to b as c is to ?", e.g. complete("man", "king", "woman", vectors)
    # a, b, c: words: a is to b as c is to ?
    # vectors: {"man": [1.0, 1.0], "king": [4.0, 1.0], ...}
    # return a word: the closest word to c
    x = np.array(vectors[c], dtype=float) + np.array(vectors[b], dtype=float) - np.array(vectors[a], dtype=float)
    _, m = max([(cos_similarity(x, k), v) for v, k in vectors.items() if v not in {a, b, c}])
    return m

