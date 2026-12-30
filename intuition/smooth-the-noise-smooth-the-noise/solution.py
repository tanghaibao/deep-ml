def smooth(previous, reading, keep):
    # previous: the smoothed value so far
    # reading: the newest reading from the sensor
    # keep: 0 to 1, how much of previous to hold on to
    # return the new smoothed value
    return previous * keep + reading * (1 - keep)
