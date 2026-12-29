import numpy as np

def edge(patch):
    # patch: 3x3 brightnesses (a numpy array), the pixel in the middle
    # patch[1][1] is the pixel, patch[0] the row above, patch[:, 0] the column to its left
    # return how strong the edge is at the pixel: how fast the brightness changes, per pixel
    patch = np.asarray(patch, dtype=float)
    across = (patch[:, 2] - patch[:, 0]).mean() / 2   # right minus left
    down   = (patch[2, :] - patch[0, :]).mean() / 2   # below minus above
    return np.hypot(across, down)              # sqrt(across² + down²)