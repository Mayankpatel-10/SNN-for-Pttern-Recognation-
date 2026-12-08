import pickle
from pathlib import Path

APP_DATA=Path(__file__).resolve().parents[1]/"artifacts"
MODEL_DIR=APP_DATA/"models"
def save_model(model, path=None):
    dest=Path(path) if path else MODEL_DIR/"latest.pkl"; dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("wb") as f: pickle.dump(model,f)
    return dest
def load_model(path=None):
    dest=Path(path) if path else MODEL_DIR/"latest.pkl"
    with dest.open("rb") as f: return pickle.load(f)
