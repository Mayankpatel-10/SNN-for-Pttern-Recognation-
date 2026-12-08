"""Run a matched LIF/ALIF comparison on MNIST or the offline Digits fallback."""
import argparse
import numpy as np
from PIL import Image

from data.dataset_loader import load_data, load_mnist
from experiments.neuron_comparison import compare_neurons, save_comparison


def _resize_digits(images):
    return np.stack([
        np.asarray(Image.fromarray(np.uint8(np.clip(image, 0, 1) * 255)).resize(
            (28, 28), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        for image in images
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mnist", "digits"), default="mnist")
    parser.add_argument("--train-samples", type=int, default=500)
    parser.add_argument("--test-samples", type=int, default=1000)
    parser.add_argument("--neurons", type=int, default=48)
    parser.add_argument("--duration", type=float, default=.05)
    parser.add_argument("--dt", type=float, default=.001)
    parser.add_argument("--encoding", choices=("Rate", "Poisson", "Latency"), default="Rate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts/results/latest_comparison.json")
    args = parser.parse_args()

    if args.dataset == "mnist":
        x_train, y_train, x_test, y_test = load_mnist()
        name = "MNIST"
    else:
        x_train, y_train, x_test, y_test, _ = load_data(seed=args.seed, test_size=.25)
        x_train, x_test = _resize_digits(x_train), _resize_digits(x_test)
        name = "sklearn Digits (8x8 resized to 28x28)"
    result = compare_neurons(
        x_train, y_train, x_test, y_test, dataset=name,
        train_limit=args.train_samples, test_limit=args.test_samples,
        encoding=args.encoding, n_neurons=args.neurons,
        duration=args.duration, dt=args.dt, seed=args.seed,
    )
    destination = save_comparison(result, args.output)
    print(f"Saved paired comparison to {destination}")
    for model, metrics in result["models"].items():
        print(f"{model}: accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['f1']:.4f}, "
              f"train={metrics['training_seconds']:.1f}s, test={metrics['evaluation_seconds']:.1f}s")
    paired = result["paired_comparison"]
    print(f"ALIF-LIF accuracy delta={paired['accuracy_delta_alif_minus_lif']:+.4f} "
          f"(95% paired bootstrap CI {paired['accuracy_delta_95pct_bootstrap_ci']})")
    print(f"ALIF-LIF macro-F1 delta={paired['macro_f1_delta_alif_minus_lif']:+.4f} "
          f"(95% paired bootstrap CI {paired['macro_f1_delta_95pct_bootstrap_ci']})")


if __name__ == "__main__":
    main()
