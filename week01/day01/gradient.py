"""Change the learning rate from 0.1 to 0.2 to 0.4 and see how the y coordinate changes."""
import numpy as np

p, lr = np.array([4.0, 3.0]), 0.2
for step in range(5):
    grad = np.array([2 * p[0], 6 * p[1]])
    p = p - lr * grad
    print(step, p.round(4))
# 0 [2.4 -0.6] | 1 [1.44 0.12] | 2 [0.864 -0.024] | 3 [0.5184 0.0048] | 4 [0.311 -0.001]