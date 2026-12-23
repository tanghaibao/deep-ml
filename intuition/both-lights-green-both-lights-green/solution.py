def chance_both(log):
    # log: a list of days, each [first_green, second_green]: 1 if that light was green that day, 0 if not
    # return the chance that both lights are green on a day
    return sum(1 for f, s in log if f == 1 and s == 1) / len(log)
