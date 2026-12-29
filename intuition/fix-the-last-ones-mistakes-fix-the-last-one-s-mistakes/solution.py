import numpy as np

def next_target(prices, team_prediction):
    # prices: what each house sold for, in $1000s, smallest house first (a numpy array)
    # team_prediction: what the team so far guesses for each house (a numpy array; all 0 before round 1)
    # return what the next stump should learn: one number per house
    return prices - team_prediction
