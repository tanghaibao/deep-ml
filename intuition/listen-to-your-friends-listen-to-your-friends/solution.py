def update(opinions, friends):
    # opinions: one number per person
    # friends: friends[i] lists the positions of person i's friends
    # return everyone's new opinion after hearing their friends (your own counts as one voice too)
    import numpy as np
    n = len(opinions)
    A = np.eye(n)
    for i in range(n):
        A[i][friends[i]] = 1
    A /= A.sum(axis=0, keepdims=True)
    return np.array(opinions) @ A
