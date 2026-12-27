def chance_first_on(roll, p):
    # roll: which roll it is, 1 for the first roll, 2 for the second, ...
    # p: the chance that one roll succeeds, e.g. 1/6 for a six on a die
    # return the chance that the first success comes on exactly this roll
    return (1 - p) ** (roll - 1) * p