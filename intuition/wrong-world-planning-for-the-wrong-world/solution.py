import math
import numpy as np

def wasted(true_chances, planned_chances):
    # true_chances: how often each outcome really happens
    # planned_chances: the chances you set your questions up for
    # return the extra yes/no questions per outcome, on average
    true_chances = np.asarray(true_chances)
    planned_chances = np.asarray(planned_chances)
    return (true_chances * (np.log2(true_chances) - np.log2(planned_chances))).sum()