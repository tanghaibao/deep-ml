import numpy as np

def drop(activations, kept, keep_chance):
    # activations: what each unit would pass on
    # kept: this time's coin flips, 1 = showed up, 0 = didn't
    # keep_chance: the chance each unit shows up
    # return what the layer passes on this time, one number per unit
    ac = np.array(activations, dtype=float)
    kept = np.array(kept)
    ac[kept == 0] = 0
    return ac / keep_chance
