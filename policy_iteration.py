import numpy as np
from environment import next_state_and_reward

def policy_initialization(n):
    return np.random.randint(0, 4, size=(n, n))

def policy_evaluation(n, pi, v, Gamma, threshold):
    max_iterations = 5000   # ⬅ anti-blocage gamma=1
    iteration = 0

    while True:
        delta = 0
        old_v = v.copy()

        for i in range(n):
            for j in range(n):
                if (i, j) in [(0,0), (n-1,n-1)]:
                    v[i, j] = 0
                    continue

                action = pi[i, j]
                (ni, nj), reward = next_state_and_reward(n, (i, j), action)

                v[i, j] = reward + Gamma * old_v[ni, nj]
                delta = max(delta, abs(v[i, j] - old_v[i, j]))

        iteration += 1
        if delta < threshold or iteration >= max_iterations:
            break

    return v


def policy_improvement(n, pi, v, Gamma):
    stable = True
    new_pi = pi.copy()

    for i in range(n):
        for j in range(n):
            if (i,j) in [(0,0),(n-1,n-1)]:
                new_pi[i,j] = -1
                continue

            best_value = -1e9
            best_action = 0

            for action in range(4):
                (ni, nj), reward = next_state_and_reward(n, (i,j), action)
                value = reward + Gamma * v[ni, nj]

                if value > best_value:
                    best_value = value
                    best_action = action

            if best_action != pi[i,j]:
                stable = False

            new_pi[i,j] = best_action

    return new_pi, stable

def policy_iteration(n, Gamma, threshold):
    pi = policy_initialization(n)
    v = np.zeros((n,n))

    while True:
        v = policy_evaluation(n, pi, v, Gamma, threshold)
        pi, stable = policy_improvement(n, pi, v, Gamma)

        if stable:
            break

    return pi, v
