import numpy as np

def pick_machine(average_wins, plays, total_plays):
    # average_wins: each machine's average payout so far (0 if never played)
    # plays: how many times each machine has been played
    # total_plays: all plays so far
    # return the position of the machine to play next (0 = the first)
    if 0 in plays:
        return plays.index(0)
    z = 1.96
    p = np.array(average_wins, dtype=float)
    plays = np.array(plays)
    s = p + 1.96 * np.sqrt(p * (1 - p) / plays)
    return np.argmax(s)