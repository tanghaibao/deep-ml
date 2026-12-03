def match(taste, movie):
    # taste: how much you like each genre [action, romance, horror, comedy]
    # movie: how much of each genre the movie has
    # return one number: how much you'll enjoy it
    import numpy as np

    return (np.array(taste, dtype=float) * np.array(movie, dtype=float)).sum()
