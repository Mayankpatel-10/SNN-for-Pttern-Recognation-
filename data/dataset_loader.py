"""MNIST loader with an on-disk cache and a clearly labeled offline fallback."""
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "dataset" / "cache"
MNIST_CACHE = DATA_DIR / "mnist.npz"

def load_data(seed=42, test_size=.25):
    """Small sklearn Digits fallback retained for offline unit tests."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    ds=load_digits(); x=ds.images.astype(np.float32)/16.; y=ds.target
    X_train, X_test, y_train, y_test = train_test_split(x,y,test_size=test_size,random_state=seed,stratify=y)
    return X_train, y_train, X_test, y_test, ds

def load_mnist(data_home=None, force_download=False):
    """Return official MNIST train/test arrays; cache under dataset/cache.

    Keras is used when installed; sklearn OpenML is the compatible fallback.
    Download errors are surfaced so the GUI can offer the local Digits dataset.
    """
    cache = Path(data_home) / "mnist.npz" if data_home else MNIST_CACHE
    if cache.exists() and not force_download:
        with np.load(cache) as z:
            return (z["x_train"].astype(np.float32)/255.0, z["y_train"].astype(np.int64),
                    z["x_test"].astype(np.float32)/255.0, z["y_test"].astype(np.int64))
    try:
        try:
            from tensorflow.keras.datasets import mnist
            (x_train, y_train), (x_test, y_test) = mnist.load_data(path=str(cache))
        except ImportError:
            from sklearn.datasets import fetch_openml
            ds = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto",
                              data_home=str(cache.parent))
            pixels = np.asarray(ds.data, dtype=np.uint8).reshape(-1, 28, 28)
            labels = np.asarray(ds.target, dtype=np.uint8)
            x_train, y_train, x_test, y_test = pixels[:60000], labels[:60000], pixels[60000:], labels[60000:]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, x_train=np.asarray(x_train, dtype=np.uint8),
                            y_train=np.asarray(y_train, dtype=np.uint8),
                            x_test=np.asarray(x_test, dtype=np.uint8),
                            y_test=np.asarray(y_test, dtype=np.uint8))
    except Exception as exc:
        raise RuntimeError(f"Could not download MNIST ({exc}). Check internet, or select the offline Digits fallback.") from exc
    return (np.asarray(x_train, dtype=np.float32) / 255.0,
            np.asarray(y_train, dtype=np.int64),
            np.asarray(x_test, dtype=np.float32) / 255.0,
            np.asarray(y_test, dtype=np.int64))
