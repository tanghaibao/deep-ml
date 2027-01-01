import numpy as np

def listen(query, keys, position):
    # query: what the word at `position` is looking for
    # keys: one row per word of the sentence, what each word is
    # position: which word is reading (0 = the first word)
    # return one share per word, future words included
    query = np.array(query, dtype=float)
    keys = np.array(keys, dtype=float)
    scores = keys @ query
    scores[position + 1:] = -np.inf
    scores = np.exp(scores - scores.max())
    scores /= scores.sum()
    return scores

