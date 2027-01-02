import numpy as np

def blend(picture, noise, noise_weight):
    # picture, noise: 16 pixels each, both spread 1, unrelated
    # noise_weight: 0 = all picture, 1 = all noise; the noise goes in times this
    # return the 16 blended pixels, still spread 1
    picture = np.array(picture)
    noise = np.array(noise)
    a = np.sqrt(1 - noise_weight ** 2)
    res = noise_weight * noise + a * picture
    return res
