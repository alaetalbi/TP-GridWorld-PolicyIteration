import numpy as np

def policy_int_to_char(n, pi):
    mapping = {0:"u", 1:"r", 2:"d", 3:"l", -1:""}
    out = np.empty((n,n), dtype=object)

    for i in range(n):
        for j in range(n):
            out[i,j] = mapping[pi[i,j]]

    return out
