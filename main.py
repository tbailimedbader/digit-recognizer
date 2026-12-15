import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# ---------- Data ----------
digits = load_digits()
X = digits.data / 16.0          # pixels go from 0-16, so we scale them to 0-1
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# One-hot encoding of the training labels (e.g. 3 -> [0,0,0,1,0,0,0,0,0,0])
y_train_onehot = np.eye(10)[y_train]


# ---------- Helper functions ----------
def relu(z):
    return np.maximum(0, z)


def softmax(z):
    # Subtracting the max avoids overflow in exp() without changing the result
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(probs, targets_onehot):
    # The small 1e-8 stops us from taking log(0)
    return -np.sum(targets_onehot * np.log(probs + 1e-8)) / len(probs)


def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    probs = softmax(z2)
    return z1, a1, probs


# ---------- Network setup ----------
n_inputs = 64       # 8x8 images
n_hidden = 32
n_classes = 10

np.random.seed(1)
W1 = np.random.randn(n_inputs, n_hidden) * 0.1
b1 = np.zeros(n_hidden)
W2 = np.random.randn(n_hidden, n_classes) * 0.1
b2 = np.zeros(n_classes)

learning_rate = 0.5
n_epochs = 1000
n_samples = len(X_train)


# ---------- Training ----------
for epoch in range(n_epochs):
    # Forward pass
    z1, a1, probs = forward(X_train, W1, b1, W2, b2)

    # Backward pass
    dz2 = (probs - y_train_onehot) / n_samples
    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0)

    dz1 = (dz2 @ W2.T) * (z1 > 0)      # (z1 > 0) is the ReLU derivative
    dW1 = X_train.T @ dz1
    db1 = np.sum(dz1, axis=0)

    # Gradient descent step
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if epoch % 100 == 0:
        loss = cross_entropy(probs, y_train_onehot)
        print(f"epoch {epoch:4d} | loss: {loss:.4f}")


# ---------- Evaluation ----------
_, _, test_probs = forward(X_test, W1, b1, W2, b2)
predictions = np.argmax(test_probs, axis=1)

accuracy = np.mean(predictions == y_test)
print(f"Test accuracy: {accuracy * 100:.2f}%")
