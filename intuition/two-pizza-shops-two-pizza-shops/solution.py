import numpy as np

def move_shops(homes, shops):
    # homes: [x, y] for each home; each orders from its nearest shop
    # shops: [x, y] for each pizza shop
    # move every shop once so its customers' squared walks add up to the least
    # (a shop nobody orders from stays put); return the new [x, y] of each shop
    homes = np.array(homes, dtype=float)
    shops = np.array(shops, dtype=float)
    sq_dist = ((homes[:, None] - shops) ** 2).sum(axis=-1)
    nearest = sq_dist.argmin(axis=1)

    moved = shops.copy()
    for i in range(len(shops)):
        customers = homes[nearest == i]
        if len(customers):
            moved[i] = customers.mean(axis=0)
    return moved.tolist()
