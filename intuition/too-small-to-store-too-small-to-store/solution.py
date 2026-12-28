import math
import numpy as np

def sentence_score(chances):
    # chances: the chance of each word in the sentence, in order
    # return one score: a likelier sentence scores higher
    return np.log(chances).sum()
