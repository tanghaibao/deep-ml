import numpy as np

def worth(rewards, patience):
    # rewards: the reward at each coming step, starting with right now
    # patience: what a reward one step later is worth, as a share of the same reward now (0 to 1)
    # return what the whole list is worth right now
    rewards = np.array(rewards)
    discounts = patience ** np.arange(len(rewards))
    return (rewards * discounts).sum()
