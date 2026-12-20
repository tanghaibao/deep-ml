import numpy as np

def settle(rule, start):
    # rule: 2x2 (a numpy array); next year's pond is rule @ pond, a pond being [tadpoles, frogs]
    # start: this year's [tadpoles, frogs] (a numpy array)
    # return mix, growth: the [tadpole share, frog share] it settles on (adding to 1), and its growth per year
    # start = np.array(start, dtype=float)
    evals, evecs = np.linalg.eig(rule)
    ll = evecs[:, -1]
    ll /= ll.sum()
    return ll, evals[-1]
