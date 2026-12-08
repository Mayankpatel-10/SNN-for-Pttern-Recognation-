"""Matched LIF versus ALIF comparison using the same Nengo experiment protocol."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from core.snn_model import simulate_features
from evaluation.metrics import evaluate
from training.trainer import train_model


def _stratified_indices(labels, limit, seed):
    labels = np.asarray(labels)
    if limit is None or limit >= len(labels):
        return np.arange(len(labels))
    if limit < len(np.unique(labels)):
        raise ValueError("Each subset must contain at least one example per class")
    selected, _ = train_test_split(
        np.arange(len(labels)), train_size=int(limit), random_state=seed,
        stratify=labels,
    )
    return np.sort(selected)


def compare_neurons(x_train, y_train, x_test, y_test, *, dataset="MNIST",
                    train_limit=500, test_limit=1000, encoding="Rate",
                    n_neurons=48, duration=.05, dt=.001, seed=42,
                    bootstrap_samples=2000):
    """Fit/evaluate both models on identical stratified splits and settings.

    Bootstrap intervals are paired by test image and summarize ALIF minus LIF
    accuracy and macro-F1. The fixed network seed makes feature coordinates
    comparable; both models receive identical images and labels.
    """
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    if len(y_train) == 0 or len(y_test) == 0 or len(y_train) != len(x_train) or len(y_test) != len(x_test):
        raise ValueError("Images and labels must be non-empty and aligned")
    if int(bootstrap_samples) < 1:
        raise ValueError("bootstrap_samples must be positive")
    train_idx = _stratified_indices(y_train, train_limit, seed)
    test_idx = _stratified_indices(y_test, test_limit, seed + 1)
    x_train, x_test = np.asarray(x_train)[train_idx], np.asarray(x_test)[test_idx]
    y_train, y_test = y_train[train_idx], y_test[test_idx]
    predictions, summaries = {}, {}
    for neuron in ("LIF", "ALIF"):
        started = perf_counter()
        model = train_model(x_train, y_train, neuron=neuron, encoding=encoding,
                            n_neurons=n_neurons, duration=duration, dt=dt,
                            seed=seed)
        train_wall = perf_counter() - started
        pred, total_spikes = [], 0
        eval_started = perf_counter()
        for image in x_test:
            counts, spikes = simulate_features(
                image, neuron, encoding, n_neurons, duration, dt, seed
            )
            pred.append(int(model["decoder"].predict([counts])[0]))
            total_spikes += int(np.count_nonzero(spikes))
        eval_wall = perf_counter() - eval_started
        metrics = evaluate(y_test, pred)
        predictions[neuron] = np.asarray(pred)
        summaries[neuron] = {
            **{key: metrics[key] for key in
               ("accuracy", "precision", "recall", "f1", "confusion_matrix", "per_class_accuracy")},
            "training_seconds": float(train_wall),
            "evaluation_seconds": float(eval_wall),
            "mean_evaluation_seconds_per_image": float(eval_wall / len(y_test)),
            "total_hidden_spikes": total_spikes,
            "mean_hidden_spikes_per_image": float(total_spikes / len(y_test)),
            "training_accuracy": model["training_accuracy"],
        }

    lif_correct = predictions["LIF"] == y_test
    alif_correct = predictions["ALIF"] == y_test
    # Paired bootstrap of the class-balanced F1 score difference.
    rng = np.random.default_rng(seed + 2)
    boot = np.empty((bootstrap_samples, 2), dtype=float)
    class_indices = [np.flatnonzero(y_test == label) for label in np.unique(y_test)]
    for b in range(bootstrap_samples):
        sample = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        labels = y_test[sample]
        boot[b] = (
            accuracy_score(labels, predictions["ALIF"][sample])
            - accuracy_score(labels, predictions["LIF"][sample]),
            f1_score(labels, predictions["ALIF"][sample], average="macro", zero_division=0)
            - f1_score(labels, predictions["LIF"][sample], average="macro", zero_division=0),
        )
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "protocol": "paired_stratified_holdout",
        "configuration": {
            "training_samples": len(y_train), "test_samples": len(y_test),
            "training_indices": train_idx.tolist(), "test_indices": test_idx.tolist(),
            "encoding": encoding, "n_neurons": int(n_neurons),
            "duration_seconds": float(duration), "dt_seconds": float(dt),
            "seed": int(seed), "bootstrap_samples": int(bootstrap_samples),
            "decoder": "linear SVM (C=2)",
        },
        "models": summaries,
        "paired_comparison": {
            "accuracy_delta_alif_minus_lif": float(alif_correct.mean() - lif_correct.mean()),
            "macro_f1_delta_alif_minus_lif": float(summaries["ALIF"]["f1"] - summaries["LIF"]["f1"]),
            "accuracy_delta_95pct_bootstrap_ci": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
            "macro_f1_delta_95pct_bootstrap_ci": np.percentile(boot[:, 1], [2.5, 97.5]).tolist(),
            "both_correct": int(np.sum(lif_correct & alif_correct)),
            "lif_only_correct": int(np.sum(lif_correct & ~alif_correct)),
            "alif_only_correct": int(np.sum(~lif_correct & alif_correct)),
            "both_incorrect": int(np.sum(~lif_correct & ~alif_correct)),
        },
        "predictions": {name: pred.tolist() for name, pred in predictions.items()},
        "test_labels": y_test.tolist(),
    }
    return result


def save_comparison(result, path=None):
    destination = Path(path or "artifacts/results/latest_comparison.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return destination
