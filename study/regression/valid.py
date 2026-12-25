import numpy as np


def score(y, p):
    e = np.abs(y - p)
    return np.array([e.mean(), np.sqrt((e**2).mean()), (e / y).mean()])
