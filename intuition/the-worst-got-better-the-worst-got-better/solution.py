import numpy as np

def expected_retest(first, second, score):
    # first: each student's score on test 1 (a list)
    # second: the same students' scores on test 2, in the same order (a list)
    # score: a test-1 score, e.g. 55
    # return the expected test-2 score of a student who scored that on test 1, e.g. 61.0
    x = np.array(first, dtype=float)
    y = np.array(second, dtype=float)
    A = np.vstack([x, np.ones(len(x))]).T
    m, c = np.linalg.lstsq(A, y)[0]
    return m * score + c
