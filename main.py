import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

data = load_digits()
X = data.data / 16
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

Y = np.zeros((len(y_train), 10))
for i in range(len(y_train)):
    Y[i, y_train[i]] = 1


def softmax(z):
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)


np.random.seed(1)
W1 = np.random.randn(64, 32) * 0.1
b1 = np.zeros(32)
W2 = np.random.randn(32, 10) * 0.1
b2 = np.zeros(10)

lr = 0.5
n = len(X_train)

for epoch in range(1000):
    z1 = X_train.dot(W1) + b1
    a1 = np.maximum(z1, 0)
    z2 = a1.dot(W2) + b2
    out = softmax(z2)

    dz2 = (out - Y) / n
    dW2 = a1.T.dot(dz2)
    db2 = np.sum(dz2, axis=0)

    dz1 = dz2.dot(W2.T) * (z1 > 0)
    dW1 = X_train.T.dot(dz1)
    db1 = np.sum(dz1, axis=0)

    W1 = W1 - lr * dW1
    b1 = b1 - lr * db1
    W2 = W2 - lr * dW2
    b2 = b2 - lr * db2

    if epoch % 100 == 0:
        loss = -np.sum(Y * np.log(out + 1e-8)) / n
        print("epoch", epoch, "loss", round(loss, 4))

a1 = np.maximum(X_test.dot(W1) + b1, 0)
out = softmax(a1.dot(W2) + b2)
pred = np.argmax(out, axis=1)

accuracy = np.mean(pred == y_test)
print("accuracy :", round(accuracy * 100, 2), "%")
