import numpy as np

def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    return ((np.array(forecast) - np.array(actual)) ** 2).mean()
