def bend(value):
    # value: one number arriving at a hidden unit, e.g. 2 or -2
    # return the number that unit passes on
    return max(value, 0)
