import numpy as np
from environment import next_state_and_reward

def value_iteration(n, Gamma, threshold):
    V = np.zeros((n,n))

    while True:
        delta = 0
        new_V = V.copy()

        for i in range(n):
            for j in range(n):
                if (i,j) in [(0,0),(n-1,n-1)]:
                    continue

                values = []
                for action in range(4):
                    (ni, nj), reward = next_state_and_reward(n, (i,j), action)
                    values.append(reward + Gamma * V[ni, nj])

                new_V[i,j] = max(values)
                delta = max(delta, abs(new_V[i,j] - V[i,j]))

        V = new_V

        if delta < threshold:
            break

    return V

def greedy_policy_from_value(n, V, Gamma):
    pi = np.zeros((n,n), dtype=int)

    for i in range(n):
        for j in range(n):
            if (i,j) in [(0,0),(n-1,n-1)]:
                pi[i,j] = -1
                continue

            best_value = -1e9
            best_action = 0

            for action in range(4):
                (ni, nj), reward = next_state_and_reward(n, (i,j), action)
                value = reward + Gamma * V[ni, nj]

                if value > best_value:
                    best_value = value
                    best_action = action

            pi[i,j] = best_action

    return pi
