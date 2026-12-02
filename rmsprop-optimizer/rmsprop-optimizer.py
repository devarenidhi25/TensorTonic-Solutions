
import numpy as np

def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:

    w = np.asarray(w, dtype=float)
    g = np.asarray(g, dtype=float)
    s = np.asarray(s, dtype=float)

    # Step 1: Update running squared gradient average
    s_new = beta * s + (1 - beta) * (g ** 2)

    # Step 2: Update parameters
    w_new = w - (lr * g) / (np.sqrt(s_new) + eps)

    return w_new, s_new
