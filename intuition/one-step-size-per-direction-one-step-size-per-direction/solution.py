import numpy as np

def steps(slopes_seen, step_size):
    # slopes_seen: one list per direction, every slope felt so far
    # step_size: the biggest step you'd ever take
    # return the step to take now in each direction
    slopes_seen = np.asarray(slopes_seen)
    avg = -slopes_seen.mean(axis=-1)
    size = np.sqrt((slopes_seen ** 2).mean(axis=-1))
    return  avg / size * step_size
