import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ---------- Data ----------
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)           # float32: half the memory, faster matmuls

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- Helpers ----------
def forward(X, W1, b1, W2, b2):
    a1 = np.maximum(X @ W1 + b1, 0)          # ReLU
    p = a1 @ W2 + b2
    p -= p.max(axis=1, keepdims=True)        # numerical stability
    np.exp(p, out=p)                         # in-place: no extra arrays
    p /= p.sum(axis=1, keepdims=True)
    return a1, p                             # z1 not needed: (a1 > 0) == (z1 > 0)

def loss_and_acc(probs, labels):
    idx = np.arange(len(labels))
    loss = -np.log(probs[idx, labels] + 1e-8).mean()   # no one-hot matrix needed
    acc = (probs.argmax(axis=1) == labels).mean()
    return loss, acc

# ---------- Network ----------
rng = np.random.default_rng(1)
n_in, n_hidden, n_classes = 64, 32, 10

params = [
    (rng.standard_normal((n_in, n_hidden)) * np.sqrt(2.0 / n_in)).astype(np.float32),
    np.zeros(n_hidden, np.float32),
    (rng.standard_normal((n_hidden, n_classes)) * np.sqrt(2.0 / n_hidden)).astype(np.float32),
    np.zeros(n_classes, np.float32),
]
W1, b1, W2, b2 = params

# Adam state
m = [np.zeros_like(p) for p in params]
v = [np.zeros_like(p) for p in params]
lr, beta1, beta2, eps = 1e-2, 0.9, 0.999, 1e-8
t = 0

n_epochs, batch_size = 50, 64
n_samples = len(X_train)

# ---------- Training ----------
for epoch in range(n_epochs):
    perm = rng.permutation(n_samples)
    for start in range(0, n_samples, batch_size):
        idx = perm[start:start + batch_size]
        xb, yb = X_train[idx], y_train[idx]

        # Forward
        a1, dz2 = forward(xb, W1, b1, W2, b2)

        # Backward (softmax + cross-entropy gradient: probs - onehot)
        dz2[np.arange(len(yb)), yb] -= 1
        dz2 /= len(yb)
        dz1 = (dz2 @ W2.T) * (a1 > 0)
        grads = [xb.T @ dz1, dz1.sum(axis=0), a1.T @ dz2, dz2.sum(axis=0)]

        # Adam update (in place)
        t += 1
        c1, c2 = 1 - beta1**t, 1 - beta2**t
        for p, g, m_i, v_i in zip(params, grads, m, v):
            m_i *= beta1; m_i += (1 - beta1) * g
            v_i *= beta2; v_i += (1 - beta2) * g * g
            p -= lr * (m_i / c1) / (np.sqrt(v_i / c2) + eps)

    if epoch % 10 == 0 or epoch == n_epochs - 1:
        _, probs = forward(X_train, W1, b1, W2, b2)
        loss, acc = loss_and_acc(probs, y_train)
        print(f"epoch {epoch:3d} | loss: {loss:.4f} | train acc: {acc * 100:.2f}%")

# ---------- Evaluation ----------
_, test_probs = forward(X_test, W1, b1, W2, b2)
print(f"Test accuracy: {loss_and_acc(test_probs, y_test)[1] * 100:.2f}%")
