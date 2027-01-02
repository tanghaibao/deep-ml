import numpy as np

def estimate(ratings, asked_chances, wanted_chances):
    # ratings[i]: what the i-th person you asked said (1 to 10)
    # asked_chances[i]: how common their kind is in the crowd you asked
    # wanted_chances[i]: how common their kind is in the crowd you want
    # return the average rating you'd expect in the crowd you want
    ratings = np.array(ratings, dtype=float)
    asked_chances = np.array(asked_chances, dtype=float)
    wanted_chances = np.array(wanted_chances, dtype=float)
    return (ratings * wanted_chances / asked_chances).mean()

