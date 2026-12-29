import numpy as np

def ranking_score(scores, sick):
    # scores: the test's score for each patient, higher = more likely sick
    # sick: 1 if that patient is sick, 0 if healthy
    # return how well the scores rank sick above healthy:
    # 1 = perfect, 0.5 = coin flip, 0 = exactly backwards
    y_true = np.asarray(sick, dtype=bool)
    y_score = np.asarray(scores)

    # Sort scores descending
    desc_idx = np.argsort(y_score)[::-1]
    y_score = y_score[desc_idx]
    y_true = y_true[desc_idx]

    # Find indices where score changes (to group ties at the same threshold)
    distinct_idx = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_idx, len(y_true) - 1]

    # Cumulative TP and FP at each unique threshold
    tps = np.cumsum(y_true)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    # Prepend (0, 0) for the starting threshold above max(y_score)
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    tpr = tps / tps[-1]
    fpr = fps / fps[-1]

    auc = np.trapz(tpr, fpr)
    return auc
