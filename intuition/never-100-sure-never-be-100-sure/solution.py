import numpy as np

def target(correct, classes, doubt):
    # correct: the right class's number (0 is the first)
    # classes: how many classes there are
    # doubt: 0 to 1, how much of your belief to spread around
    # return the chance to train toward for each class
    p = np.ones(classes) * (doubt / classes)
    p[correct] = 1 - (classes - 1) * (doubt / classes)
    return p
