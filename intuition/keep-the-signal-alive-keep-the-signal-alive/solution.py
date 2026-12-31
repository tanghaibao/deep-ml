import math

def weight_size(inputs_per_unit, relu):
    # inputs_per_unit: how many inputs each unit adds up
    # relu: True when a ReLU follows every layer
    # return how big the random starting weights should be, e.g. 0.5
    return math.sqrt((1 + relu) / inputs_per_unit)
