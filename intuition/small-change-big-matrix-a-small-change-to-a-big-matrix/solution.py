import numpy as np

def compress(change):
    # change: a list of rows, every row the same pattern times some amount
    # return [column, row] with change[i][j] == column[i] * row[j]
    change = np.array(change, dtype=float)
    u, s, vh = np.linalg.svd(change, full_matrices=False)
    return u[:, 0] * s[0], vh[0]
