import numpy as np

def fair_price(payouts, chances):
    # payouts: what each outcome pays, e.g. [100, 0]
    # chances: how likely each outcome is, e.g. [0.1, 0.9] (they add up to 1)
    # return what is fair to pay to play once
    payouts = np.array(payouts)
    chances = np.array(chances)
    return (payouts * chances).sum()
