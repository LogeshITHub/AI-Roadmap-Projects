"""Project 04 (Part 1) - Neural Network from Scratch with NumPy
============================================================
No PyTorch here on purpose: every forward pass and every gradient is written by hand.

Covers:
  - weights, biases, layers
  - ReLU + Sigmoid activations
  - forward propagation
  - Binary Cross-Entropy loss
  - backpropagation (manual chain rule)
  - gradient checking (numeric vs analytic)
  - mini-batch gradient descent
  - train/test split, standardization, accuracy, confusion matrix, F1

Task: classify breast cancer tumors (malignant=0 vs benign=1) from 30 features.
Run:  python nn_from_scratch.py
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class NeuralNetwork:
    """2-layer network: input -> ReLU hidden -> sigmoid output."""

    def __init__(self, n_input, n_hidden=16, n_output=1, lr=0.05, seed=42):
        rng = np.random.default_rng(seed)
        # He initialization for ReLU layers (good default)
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_input), size=(n_input, n_hidden))
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(0, np.sqrt(1.0 / n_hidden), size=(n_hidden, n_output))
        self.b2 = np.zeros((1, n_output))
        self.lr = lr

    # ---------- activations ----------
    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def sigmoid(z):
        # clip to avoid overflow in exp
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    # ---------- forward ----------
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1          # linear 1
        self.a1 = self.relu(self.z1)             # activation 1
        self.z2 = self.a1 @ self.W2 + self.b2    # linear 2
        self.a2 = self.sigmoid(self.z2)          # output probability
        return self.a2

    # ---------- loss ----------
    @staticmethod
    def bce_loss(y_true, y_pred):
        eps = 1e-12
        return -np.mean(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps))

    # ---------- backward (the important part) ----------
    def backward(self, X, y):
        m = X.shape[0]
        # dL/dz2 = (sigmoid output - y) for BCE + sigmoid  (nice cancellation)
        dz2 = (self.a2 - y) / m
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        # backprop through layer 2 -> layer 1
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0)   # derivative of ReLU is 1 where z1 > 0 else 0
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        return dW1, db1, dW2, db2

    def step(self, grads):
        dW1, db1, dW2, db2 = grads
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    # ---------- training ----------
    def fit(self, X, y, epochs=150, batch_size=32, seed=0):
        rng = np.random.default_rng(seed)
        losses = []
        n = X.shape[0]
        for epoch in range(epochs):
            perm = rng.permutation(n)                 # shuffle each epoch
            Xs, ys = X[perm], y[perm]
            for start in range(0, n, batch_size):     # mini-batches
                xb = Xs[start:start + batch_size]
                yb = ys[start:start + batch_size]
                self.forward(xb)
                grads = self.backward(xb, yb)
                self.step(grads)
            loss = self.bce_loss(y, self.forward(X))
            losses.append(loss)
            if epoch % 25 == 0 or epoch == epochs - 1:
                acc = accuracy_score(y.ravel(), (self.forward(X) > 0.5).astype(int))
                print(f"epoch {epoch:3d} | loss={loss:.4f} | train_acc={acc:.3f}")
        return losses

    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)


def gradient_check(net, X, y, eps=1e-5):
    """Verify backprop by comparing analytic gradient with numeric finite difference."""
    net.forward(X)
    dW1, _, _, _ = net.backward(X, y)

    original = net.W1[0, 0]
    net.W1[0, 0] = original + eps
    loss_plus = net.bce_loss(y, net.forward(X))
    net.W1[0, 0] = original - eps
    loss_minus = net.bce_loss(y, net.forward(X))
    net.W1[0, 0] = original

    numeric = (loss_plus - loss_minus) / (2 * eps)
    analytic = dW1[0, 0]
    print(f"gradient_check W1[0,0]: numeric={numeric:.6f}  analytic={analytic:.6f}  "
          f"diff={abs(numeric - analytic):.2e}")
    return abs(numeric - analytic) < 1e-4


def main():
    print("=" * 62)
    print("PART 1 - NumPy Neural Network on Breast Cancer dataset")
    print("=" * 62)

    data = load_breast_cancer()
    X = data.data
    y = data.target.reshape(-1, 1).astype(np.float64)

    # preprocessing: split first, then fit scaler on train only (no data leakage!)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    print(f"train={X_train.shape}  test={X_test.shape}  features={X.shape[1]}")

    net = NeuralNetwork(n_input=X.shape[1], n_hidden=16, n_output=1, lr=0.05)
    print(f"W1={net.W1.shape} b1={net.b1.shape} W2={net.W2.shape} b2={net.b2.shape}")

    print("\n[1] Gradient check (verify backprop math):")
    ok = gradient_check(net, X_train[:32], y_train[:32])
    print("gradient check passed:", ok)

    print("\n[2] Training with mini-batch gradient descent:")
    losses = net.fit(X_train, y_train, epochs=150, batch_size=32)

    print("\n[3] Evaluation on unseen test data:")
    y_pred = net.predict(X_test).ravel()
    y_true = y_test.ravel().astype(int)
    print(f"test accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"precision     : {precision_score(y_true, y_pred):.4f}")
    print(f"recall        : {recall_score(y_true, y_pred):.4f}")
    print(f"F1 score      : {f1_score(y_true, y_pred):.4f}")
    print("confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_true, y_pred))

    print("\n[4] A few predictions vs true labels:")
    probs = net.forward(X_test[:5]).ravel()
    for i in range(5):
        print(f"  true={y_true[i]}  prob={probs[i]:.3f}  pred={y_pred[i]}")

    print("\nDone. Part 2: run pytorch_mnist_cnn.py for CNN, pytorch_rnn_text.py for RNN.")


if __name__ == "__main__":
    main()
