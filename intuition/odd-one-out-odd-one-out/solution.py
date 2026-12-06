import numpy as np

def oddness(value, readings):
    # value: one reading to judge
    # readings: every sensor's reading, value included
    # return how unusual value is (0 = typical)
    import numpy as np
    readings.remove(value)
    return (value - np.mean(readings)) / np.std(readings)
