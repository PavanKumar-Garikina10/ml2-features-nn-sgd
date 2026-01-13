import numpy as np
from src.nn_model import OneHiddenLayerNN
from src.activations import relu_grad

def binary_cross_entropy(p: np.ndarray, y: np.ndarray) -> float:
    """
    p: (n,1) predicted probabilities
    y: (n,) labels in {0,1}
    """
    eps = 1e-12
    y2 = y.reshape(-1, 1)
    p = np.clip(p, eps, 1 - eps)
    loss = -(y2 * np.log(p) + (1 - y2) * np.log(1 - p))
    return float(np.mean(loss))

def train_sgd(model: OneHiddenLayerNN, X: np.ndarray, y: np.ndarray,
              lr: float = 0.05, epochs: int = 80, seed: int = 1, l2: float = 0.0001):
    """
    SGD training loop (one sample at a time).
    Returns: list of average loss per epoch.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    history = []

    for ep in range(epochs):
        idx = rng.permutation(n)
        total_loss = 0.0

        for i in idx:
            Xi = X[i:i+1]   # (1,d)
            yi = y[i:i+1]   # (1,)

            # forward
            p, cache = model.forward(Xi)
            total_loss += binary_cross_entropy(p, yi)

            Xc, z1, a1, z2, pc = cache
            y2 = yi.reshape(-1, 1)

            # ---- Backprop ----
            # For sigmoid + BCE, the gradient simplifies nicely:
            # dL/dz2 = (p - y)
            dz2 = (pc - y2)                    # (1,1)

            dW2 = a1.T @ dz2 + l2 * model.W2   # (h,1)
            db2 = dz2.sum(axis=0)              # (1,)

            da1 = dz2 @ model.W2.T             # (1,h)
            dz1 = da1 * relu_grad(z1)          # (1,h)

            dW1 = Xc.T @ dz1 + l2 * model.W1   # (d,h)
            db1 = dz1.sum(axis=0)              # (h,)

            # ---- SGD update ----
            model.W2 -= lr * dW2
            model.b2 -= lr * db2
            model.W1 -= lr * dW1
            model.b1 -= lr * db1

        history.append(total_loss / n)

    return history
