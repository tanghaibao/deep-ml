import numpy as np

def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect, 0 for no better than always guessing the average
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    loss = ((actual - predicted) ** 2).sum()
    guess = ((actual - actual.mean()) ** 2).sum()
    return (guess - loss) / guess