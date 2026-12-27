def expected_boxes(toys, have):
    # toys: how many different toys the set has, each as likely to be in a box
    # have: how many different toys you have so far
    # return how many more boxes you'll buy, on average, to complete the set
    e = 0
    for _ in range(toys - have):
        e += toys / (toys - have)
        have += 1
    return e
