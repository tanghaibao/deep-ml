import numpy as np

LENGTH_WEIGHT = .75

def about(times, page_length, average_length, enough):
    # times: how often the word appears on the page
    # page_length: words on this page, average_length: words on an average page
    # enough: after about this many mentions (on an average page) more barely matter
    # return 0 to 1: how much the page is about the word
    if times <= 0:
        return 0.0
    enough_here = enough * page_length / average_length
    return times / (times + enough_here)