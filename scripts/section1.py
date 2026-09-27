#!/usr/bin/env python3
# add import and helper functions here
import numpy as np

if __name__ == "__main__":
     # Task 3.1.3: matrix multiplication    
    np.random.seed(42)    
    A = np.random.normal(size=(4, 4))    
    B = np.random.normal(size=(4, 2))    
    print(A @ B)
    
    # Task 3.1.4: pairwise squared distances
    np.random.seed(42)
    x = np.random.normal(size=(4, 10))
    
    diff = x[:, None, :] - x[None, :, :]
    D = np.sum(np.square(diff), axis=2)
    print(diff.shape)
    print(D)