import numpy as np

def forgetting_cost(old_weights, new_weights, importance):
    # old_weights: where the old task left each weight
    # new_weights: where they are now
    # importance: how much the old task's loss rises if that weight moves by 1
    # return one number: the cost of the move
    old_weights = np.array(old_weights, dtype=float)
    new_weights = np.array(new_weights, dtype=float)
    importance = np.array(importance, dtype=float)
    return (((new_weights - old_weights) ** 2) * importance).sum()
