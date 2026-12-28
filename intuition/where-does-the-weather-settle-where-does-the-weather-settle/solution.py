import numpy as np

def long_run_shares(tomorrow):
    # tomorrow: tomorrow[i][j] is the chance tomorrow is weather j when today is weather i (a numpy array, each row adds up to 1)
    # return the long-run share of days in each weather, in the table's order, adding up to 1, e.g. [0.6, 0.4]
    tomorrow = np.array(tomorrow)
    evals, evecs = np.linalg.eig(tomorrow.T)
    ev = evecs[:, 0]
    ev /= ev.sum()
    return ev
