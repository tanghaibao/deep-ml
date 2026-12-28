import numpy as np

def perplexity(chances):
    # chances: the chance the model gave each actual next word
    # return how confused it was, as "like choosing among k words"
    chances = np.array(chances, dtype=float)
    e = np.log(chances).mean()
    return 1 / np.exp(e)
