import numpy as np
import matplotlib.pyplot as plt

from src.data import make_xor
from src.nn_model import OneHiddenLayerNN
from src.nn_train import train_sgd
from src.metrics import accuracy

def plot_loss(history):
    plt.figure()
    plt.plot(range(1, len(history) + 1), history)
    plt.title("NN Training Loss vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.show()

def plot_decision_boundary(model, X, y, title="Decision Boundary"):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xs = np.linspace(x_min, x_max, 250)
    ys = np.linspace(y_min, y_max, 250)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]

    preds = model.predict(grid).reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, preds, alpha=0.25)
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.show()

def main():
    # 1) Data (nonlinear)
    X, y = make_xor(n=400, noise=0.20, seed=42)

    # 2) Model
    model = OneHiddenLayerNN(n_features=2, hidden_size=16, seed=42)

    # 3) Train with SGD
    history = train_sgd(model, X, y, lr=0.05, epochs=80, seed=1, l2=0.0001)

    # 4) Evaluate
    preds = model.predict(X)
    acc = accuracy(y, preds)

    print("Train accuracy:", acc)
    print("Last epoch loss:", history[-1])

    # 5) Visualize
    plot_loss(history)
    plot_decision_boundary(model, X, y, title=f"NN Decision Boundary (acc={acc:.3f})")

if __name__ == "__main__":
    main()
