"""Small paired LIF/ALIF comparison using the offline Digits dataset."""
import numpy as np
from PIL import Image

from data.dataset_loader import load_data
from experiments.neuron_comparison import compare_neurons, save_comparison


def resize(images):
    return np.stack([
        np.asarray(Image.fromarray(np.uint8(np.clip(image, 0, 1) * 255)).resize(
            (28, 28), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        for image in images
    ])


if __name__ == "__main__":
    x_train, y_train, x_test, y_test, _ = load_data(seed=42)
    result = compare_neurons(
        resize(x_train), y_train, resize(x_test), y_test,
        dataset="sklearn Digits (8x8 resized to 28x28)",
        train_limit=50, test_limit=20, n_neurons=40,
        duration=.04, seed=42,
    )
    path = save_comparison(result, "artifacts/results/smoke_comparison.json")
    print(f"Saved paired smoke comparison to {path}")
    for name, metrics in result["models"].items():
        print(f"{name}: accuracy={metrics['accuracy']:.3f}, macro_f1={metrics['f1']:.3f}")
