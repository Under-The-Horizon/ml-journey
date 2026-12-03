import numpy as np
"""Change the learning rate from 0.1 to 02 to 0.4 and see how the y coordinate changes"""
p, lr = np.array([4.0, 3.0]), 0.2
for step in range(5):
    grad = np.array([2 * p[0], 6 * p[1]])
    p = p - lr * grad
    print(step, p.round(4))
# 0 [3.2 1.2] | 1 [2.56 0.48] | 2 [2.048 0.192] | 3 [1.6384 0.0768] | 4 [1.3107 0.0307]