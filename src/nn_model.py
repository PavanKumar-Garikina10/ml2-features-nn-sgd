import numpy as np
from src.activations import relu, sigmoid

class OneHiddenLayerNN:
    """
    One-hidden-layer neural network for binary classification.

    Forward:
      z1 = X @ W1 + b1
      a1 = ReLU(z1)
      z2 = a1 @ W2 + b2
      p  = sigmoid(z2)   (probability of class 1)
    """

    def __init__(self, n_features: int, hidden_size: int = 16, seed: int = 42):
        rng = np.random.default_rng(seed)

        # He initialization for ReLU layer (helps training)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(n_features, hidden_size))
        self.b1 = np.zeros(hidden_size, dtype=float)

        # Small init for output layer
        self.W2 = rng.normal(0.0, 0.01, size=(hidden_size, 1))
        self.b2 = np.zeros(1, dtype=float)

    def forward(self, X: np.ndarray):
        """
        Returns:
          p: (n,1) probabilities
          cache: values needed for backprop
        """
        z1 = X @ self.W1 + self.b1          # (n,h)
        a1 = relu(z1)                       # (n,h)
        z2 = a1 @ self.W2 + self.b2         # (n,1)
        p = sigmoid(z2)                     # (n,1)

        cache = (X, z1, a1, z2, p)
        return p, cache

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Returns class labels {0,1} of shape (n,)
        """
        p, _ = self.forward(X)
        return (p.ravel() >= 0.5).astype(int)
