import numpy as np

def sees(widths, steps):
    # widths: how wide each layer's window is, first layer first
    # steps: how far each layer's window moves each time
    # return how many input pixels one output of the last layer sees
    ans = 1
    for w, s in zip(widths[::-1], steps[::-1]):
        ans = w + (ans - 1) * s
    return ans