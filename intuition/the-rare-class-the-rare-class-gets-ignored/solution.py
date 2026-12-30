import numpy as np

def weights(labels):
    # labels: each payment's kind, 0 for honest and 1 for fraud (some shops have a kind 2 too) (a numpy array)
    # return one weight per payment: how much its mistake counts when the model trains
    labels = labels.astype(int)
    counts = np.bincount(labels)
    scores = counts.sum() / counts / len(counts)
    return scores[labels]
