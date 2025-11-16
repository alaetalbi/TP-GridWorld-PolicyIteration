print(">>> environment chargé depuis :", __file__)

import numpy as np

ACTIONS = [
    (-1, 0),  # UP
    (0, 1),   # RIGHT
    (1, 0),   # DOWN
    (0, -1)   # LEFT
]

def next_state_and_reward(n, state, action):
    i, j = state

    # Terminal states
    if (i == 0 and j == 0) or (i == n-1 and j == n-1):
        return (i, j), 0

    di, dj = ACTIONS[action]
    ni, nj = i + di, j + dj

    # If out of bounds → stay in same state
    if ni < 0 or ni >= n or nj < 0 or nj >= n:
        ni, nj = i, j

    return (ni, nj), -1
