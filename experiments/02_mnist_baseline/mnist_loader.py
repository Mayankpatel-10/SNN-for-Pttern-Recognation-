from sklearn.datasets import fetch_openml
import numpy as np
import os


DATA_DIR = "data/processed"
os.makedirs(DATA_DIR, exist_ok=True)

print("Loading MNIST dataset...")

mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False
)

X = mnist.data.astype(np.float32)
y = mnist.target.astype(np.int64)

# Normalize pixel values from 0-255 to 0-1
X = X / 255.0

# Use standard MNIST split
X_train = X[:60000]
y_train = y[:60000]

X_test = X[60000:]
y_test = y[60000:]

# For our first experiment, use a smaller subset.
# This keeps the first SNN experiment manageable.
X_train_small = X_train[:1000]
y_train_small = y_train[:1000]

X_test_small = X_test[:200]
y_test_small = y_test[:200]

np.savez_compressed(
    f"{DATA_DIR}/mnist_baseline.npz",
    X_train=X_train_small,
    y_train=y_train_small,
    X_test=X_test_small,
    y_test=y_test_small
)

print("\nMNIST loaded successfully!")

print("Training images:", X_train_small.shape)
print("Training labels:", y_train_small.shape)
print("Testing images:", X_test_small.shape)
print("Testing labels:", y_test_small.shape)

print("\nPixel range:")
print("Minimum:", X_train_small.min())
print("Maximum:", X_train_small.max())

print("\nFirst image label:", y_train_small[0])