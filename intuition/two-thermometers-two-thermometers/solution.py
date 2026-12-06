def best_guess(readings, wobbles):
    # readings: what each thermometer says, in degrees
    # wobbles: how much each one typically misses by
    # return one best estimate of the temperature
    import numpy as np
    weights = 1 / np.array(wobbles, dtype=float) ** 2
    return np.average(readings, weights=weights)
