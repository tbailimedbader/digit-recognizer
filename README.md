# Digit Recognizer

A small neural network that recognizes handwritten digits (0 to 9), written with NumPy.

## How it works

- Dataset: the `digits` dataset from scikit-learn (1797 images of 8x8 pixels)
- Network: 64 inputs, 32 hidden neurons (ReLU), 10 outputs (softmax)
- Training: gradient descent with backpropagation, 1000 epochs
- Split: 80% for training, 20% for testing

scikit-learn is only used to load and split the data. The network itself is written with NumPy.

## Installation

```
pip install -r requirements.txt
```

## Usage

```
python main.py
```

The script prints the loss every 100 epochs, then the accuracy on the test set.

## Result

About 97% accuracy on the test set.
