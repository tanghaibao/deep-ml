import numpy as np

def combine(base_chance, clue_chances):
    # base_chance: chance it was the dog before any clue
    # clue_chances: chance it was the dog with each clue alone (same base)
    # return the chance it was the dog with all the clues
    c = np.array(clue_chances)
    dog = base_chance * (c / base_chance).prod()
    cat = (1 - base_chance) * ((1 - c) / (1 - base_chance)).prod()
    return dog / (dog + cat)