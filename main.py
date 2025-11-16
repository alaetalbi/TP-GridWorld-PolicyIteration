from policy_iteration import policy_iteration
from utils import policy_int_to_char

n = 4
Gamma = [0.8, 0.9, 1]
threshold = 1e-4

for _gamma in Gamma:

    pi, v = policy_iteration(n=n, Gamma=_gamma, threshold=threshold)

    pi_char = policy_int_to_char(n=n, pi=pi)

    print()
    print("Gamma = ", _gamma)
    print()
    print(pi_char)
    print()
    print()
    print(v)
    print()
