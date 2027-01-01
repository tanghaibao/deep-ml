import numpy as np

def blur(row):
    # row: pixel brightnesses, left to right
    # return one value per pixel that has both neighbours
    # (len(row) - 2 of them)
    row = np.array(row, dtype=float)
    kernel = np.ones(3, dtype=float) / 3
    return np.convolve(row, kernel, mode="valid")
