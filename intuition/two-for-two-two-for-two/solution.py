def skill(made, shots, guess_weight):
    # made: free throws made
    # shots: free throws taken
    # guess_weight: how many shots your 50% guess is worth
    # return the chance they make the next one
    return (guess_weight * .5 + made) / (guess_weight + shots)
