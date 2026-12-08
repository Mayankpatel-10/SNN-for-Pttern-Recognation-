"""Train spike decoder on features measured from Nengo simulations."""
from time import perf_counter
import numpy as np
from sklearn.svm import SVC
from core.snn_model import simulate_features

class TrainingCancelled(Exception):
    """Raised when a user cancels between complete Nengo sample simulations."""

def train_model(x, y, neuron="LIF", encoding="Rate", n_neurons=80, duration=.1, dt=.001, seed=42, progress=None, cancel_event=None, batch_size=16):
    start=perf_counter(); feats=[]
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) != len(y) or not len(x): raise ValueError("Training images and labels must be non-empty and aligned")
    if int(batch_size) < 1: raise ValueError("batch_size must be positive")
    for batch_start in range(0, len(x), int(batch_size)):
        for i in range(batch_start, min(batch_start + int(batch_size), len(x))):
            if cancel_event is not None and cancel_event.is_set(): raise TrainingCancelled("Training cancelled by user")
            # Keep fixed connectivity so feature coordinates match during inference.
            feats.append(simulate_features(x[i],neuron,encoding,n_neurons,duration,dt,seed)[0])
            if progress: progress((i+1)/len(x))
    clf=SVC(C=2, kernel="linear", probability=True, random_state=seed).fit(np.asarray(feats),y)
    if cancel_event is not None and cancel_event.is_set(): raise TrainingCancelled("Training cancelled by user")
    return {"decoder":clf,"config":{"neuron":neuron,"encoding":encoding,"n_neurons":n_neurons,"duration":duration,"dt":dt,"seed":seed,"batch_size":int(batch_size),"input_shape":list(np.asarray(x[0]).shape),"feature":"hidden_population_spike_counts","decoder":"linear SVM"},"training_seconds":perf_counter()-start,"training_samples":len(x),"training_accuracy":float(clf.score(np.asarray(feats),y))}
