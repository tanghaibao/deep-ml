import numpy as np

def block(signal, layer_weight):
    # signal: a list of numbers coming into the block
    # layer_weight: the layer computes change = layer_weight * signal
    # return what this block passes on to the next one
    signal = np.array(signal, dtype=float) 
    signal += signal * layer_weight
    return signal
