import math

def pass_at_k(tries, correct, k):
    # tries: how many answers the model wrote
    # correct: how many of them are right
    # k: how many different answers you pick at random
    # return the chance at least one of your k is right
    return 1 - math.comb(correct, 0) * math.comb(tries - correct, k - 0) / math.comb(tries, k)