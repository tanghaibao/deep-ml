import numpy as np

def typos(a, b):
    # a: the word that was typed, e.g. "kiten"
    # b: a dictionary word to compare it with, e.g. "kitten"
    # return the fewest single-letter fixes (replace one letter, insert one, or delete one) that turn a into b
    m = len(a)
    n = len(b)
    M = np.zeros((m + 1, n + 1))
    for i in range(1, m + 1):
        M[i][0] = M[i - 1][0] + 1
    for j in range(1, n + 1):
        M[0][j] = M[0][j - 1] + 1
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            M[i][j] = min(M[i - 1][j - 1] + (1 - (a[i - 1] == b[j - 1])), M[i - 1][j] + 1, M[i][j - 1] + 1)
    return M[m][n]
