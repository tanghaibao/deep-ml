import numpy as np

def average_wait(gaps):
    # gaps: the minutes between one bus and the next, through the day, e.g. [5, 15] (a numpy array)
    # return how long a passenger who turns up at a random moment waits for the next bus, on average, in minutes
    gaps = np.array(gaps, dtype=float)
    return (gaps * gaps / gaps.sum() / 2).sum()