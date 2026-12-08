"""Image-to-current encoders used by the Nengo simulation."""
from __future__ import annotations
import numpy as np

def encode(image: np.ndarray, mode: str = "Rate", seed: int = 0, duration: float = .1, dt: float = .001) -> np.ndarray:
    """Return a time x pixel current matrix; stochastic encoding is reproducible."""
    x = np.asarray(image, dtype=float).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Image must contain finite pixels")
    x = np.clip(x, 0, 1)
    n = max(1, int(round(duration / dt)))
    if mode == "Rate":
        return np.repeat(x[None, :], n, axis=0)
    rng = np.random.default_rng(seed)
    if mode == "Poisson":
        return (rng.random((n, x.size)) < x[None, :] * .8).astype(float)
    if mode == "Latency":
        out = np.zeros((n, x.size), dtype=float)
        times = np.minimum((1 - x) * (n - 1), n - 1).astype(int)
        out[times, np.arange(x.size)] = x
        return out
    raise ValueError(f"Unknown encoding: {mode}")
