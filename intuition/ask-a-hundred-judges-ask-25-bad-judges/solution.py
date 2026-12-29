import numpy as np

def rows_for(judge, n_rows):
    # judge: which judge this is, 0 to 24
    # n_rows: how many visits the bakery logged (rows 0 to n_rows - 1)
    # return the row numbers this judge learns from, as a list (a row may appear more than once)
    return np.random.randint(n_rows, size=10)
