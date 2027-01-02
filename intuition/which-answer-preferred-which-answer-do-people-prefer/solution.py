import numpy as np

def chance_first_wins(score_first, score_second):
    # score_first, score_second: the reward model's scores for two answers
    # return the chance a person picks the first answer
    return np.exp(score_first) / (np.exp(score_first) + np.exp(score_second))
