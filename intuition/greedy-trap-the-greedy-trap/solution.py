import numpy as np

def best_sentence(first_chances, second_chances):
    # first_chances[i]: chance the sentence starts with word i
    # second_chances[i][j]: chance word j comes next, after word i
    # return [i, j], the most likely sentence
    first_chances = np.array(first_chances, dtype=float)
    second_chances = np.array(second_chances, dtype=float)
    total = first_chances[:, None] * second_chances
    idx = np.argmax(total)
    return np.unravel_index(idx, total.shape)