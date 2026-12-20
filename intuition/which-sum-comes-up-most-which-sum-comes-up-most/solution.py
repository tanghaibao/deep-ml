def chance_of_total(total, sides_a, sides_b):
    # total: the sum the two dice should add up to
    # sides_a, sides_b: how many faces each die has (6 for an ordinary die), numbered from 1
    # return the chance that one roll of the two dice adds up to total
    count = 0
    for a in range(1, sides_a + 1):
        for b in range(1, sides_b + 1):
            if a + b == total:
                count += 1
    return count / (sides_a * sides_b)
