import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid activation: maps values to (0,1)
    """
    z = np.clip(z, -50, 50)  # numerical stability
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_grad_from_output(s: np.ndarray) -> np.ndarray:
    """
    Derivative of sigmoid using its output s = sigmoid(z):
      ds/dz = s*(1-s)
    """
    return s * (1.0 - s)

def relu(z: np.ndarray) -> np.ndarray:
    """
    ReLU activation: max(0, z)
    """
    return np.maximum(0.0, z)

def relu_grad(z: np.ndarray) -> np.ndarray:
    """
    Derivative of ReLU:
      1 if z>0 else 0
    """
    return (z > 0.0).astype(float)
