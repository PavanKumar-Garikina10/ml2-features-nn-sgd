import numpy as np

def make_xor(n=400, noise=0.20, seed=42):
    """
    XOR dataset in 2D (non-linearly separable).
    Returns:
      X: (n, 2)
      y: (n,) values in {0,1}
    """
    rng = np.random.default_rng(seed)

    # Uniform points in a square
    X = rng.uniform(-1.0, 1.0, size=(n, 2))

    # XOR rule: class 1 when signs differ, else 0
    y = (X[:, 0] * X[:, 1] < 0).astype(int)

    # Add Gaussian noise to make it more realistic
    X = X + rng.normal(0.0, noise, size=X.shape)

    return X, y
