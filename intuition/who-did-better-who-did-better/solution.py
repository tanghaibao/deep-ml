def standout(score, class_scores):
    # score: one student's mark
    # class_scores: every mark in their class, theirs included
    # return how unusual it is: 0 = average, positive = above
    import numpy as np
    scores = np.array(class_scores, dtype=float)
    return (score - np.mean(scores)) / np.std(scores)
