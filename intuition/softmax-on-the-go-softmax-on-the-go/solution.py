import math
import numpy as np

def update(state, score):
    # state: [biggest score so far, total of exp(s - biggest)], or None at the start
    # score: the score that just arrived
    # return the new state
    if state is None:
        biggest = score
        total = 1
    else:
        biggest_so_far, total_so_far = state
        biggest = max(biggest_so_far, score)
        total = total_so_far * np.exp(biggest_so_far - biggest) + np.exp(score - biggest)
    return [biggest, total]
