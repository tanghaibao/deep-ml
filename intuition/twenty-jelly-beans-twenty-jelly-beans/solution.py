def threshold(tests, overall):
    # tests: how many separate tests you run
    # overall: the chance of ANY false alarm you can live with, e.g. 0.05
    # return the threshold to use for each test
    return overall / tests
