import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# ---------- Data ----------
digits = load_digits()
X = digits.data / 16.0          # pixels go from 0-16, so we scale them to 0-1
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y   # keeps class balance in both sets
)

y_train_onehot = np.eye(10)[y_train]


# ---------- Helper functions ----------
def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(probs, targets_onehot):
    return -np.sum(targets_onehot * np.log(probs + 1e-8)) / len(probs)


def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    probs = softmax(z2)
    return z1, a1, probs


def accuracy(probs, labels):
    return np.mean(np.argmax(probs, axis=1) == labels)


# ---------- Network setup ----------
n_inputs = 64       # 8x8 images
n_hidden = 32
n_classes = 10

rng = np.random.default_rng(1)
# He initialisation: better suited to ReLU than a fixed 0.1 scale
W1 = rng.standard_normal((n_inputs, n_hidden)) * np.sqrt(2.0 / n_inputs)
b1 = np.zeros(n_hidden)
W2 = rng.standard_normal((n_hidden, n_classes)) * np.sqrt(2.0 / n_hidden)
b2 = np.zeros(n_classes)

learning_rate = 0.5
n_epochs = 1000
n_samples = len(X_train)
loss_history = []


# ---------- Training ----------
for epoch in range(n_epochs):
    # Forward pass
    z1, a1, probs = forward(X_train, W1, b1, W2, b2)
    loss = cross_entropy(probs, y_train_onehot)
    loss_history.append(loss)

    # Backward pass
    dz2 = (probs - y_train_onehot) / n_samples
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)

    dz1 = (dz2 @ W2.T) * (z1 > 0)      # (z1 > 0) is the ReLU derivative
    dW1 = X_train.T @ dz1
    db1 = dz1.sum(axis=0)

    # Gradient descent step
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if epoch % 100 == 0 or epoch == n_epochs - 1:
        print(f"epoch {epoch:4d} | loss: {loss:.4f} | "
              f"train acc: {accuracy(probs, y_train) * 100:.2f}%")


# ---------- Evaluation ----------
_, _, test_probs = forward(X_test, W1, b1, W2, b2)
predictions = np.argmax(test_probs, axis=1)

print(f"Test accuracy: {accuracy(test_probs, y_test) * 100:.2f}%")
