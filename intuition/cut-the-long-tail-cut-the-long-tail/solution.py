import numpy as np

def keep(chances, share):
    # chances: one per word, adding up to 1
    # share: how much of the chance the kept words should cover
    # return the indexes of the words to keep
    total = 0
    res = []
    high = np.argsort(chances)[::-1]
    for h in high:
        total += chances[h]
        if total >= share:
            res.append(h)
            break
        else:
            res.append(h)
    return res