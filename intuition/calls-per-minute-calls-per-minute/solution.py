import math

def chance_of_calls(rate, calls):
    # rate: how many calls the line gets in a minute, on average, e.g. 3 (may be a fraction, e.g. 0.5)
    # calls: how many calls you want in one minute, exactly
    # return the chance that a minute brings exactly that many calls
    return math.exp(-rate) * rate ** calls / math.factorial(calls)
