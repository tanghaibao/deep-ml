def chance_sick(base_rate, catch_rate, false_alarm_rate):
    # base_rate: share of people who have the disease
    # catch_rate: chance a sick person tests positive
    # false_alarm_rate: chance a healthy person tests positive
    # someone tested positive: return the chance they are sick
    return base_rate * catch_rate / (base_rate * catch_rate + (1 - base_rate) * false_alarm_rate)