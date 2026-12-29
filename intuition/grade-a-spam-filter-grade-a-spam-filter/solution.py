def filter_score(precision, recall):
    # precision: share of flagged emails that really are spam
    # recall: share of all spam that got flagged
    # return one score from 0 (useless) to 1 (perfect)
    if precision + recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)
