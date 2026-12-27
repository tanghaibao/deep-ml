import numpy as np

def expected_empty(customers, popularity):
    # customers: how many customers come in tonight
    # popularity: popularity[i] is the chance a customer picks table i (they add up to 1)
    # return how many tables nobody picks, on average
    customers = np.array(customers, dtype=float)
    popularity = np.array(popularity)
    p_empty = (1 - popularity) ** customers
    return p_empty.sum()
