"""Conventional ANN baseline, kept distinct from the Nengo SNN pipeline."""
from time import perf_counter
import numpy as np
from sklearn.neural_network import MLPClassifier

def train_ann_baseline(images,labels,seed=42):
    x=np.asarray(images).reshape(len(images),-1)
    start=perf_counter()
    clf=MLPClassifier(hidden_layer_sizes=(64,),activation="relu",solver="adam",max_iter=300,random_state=seed,early_stopping=True)
    clf.fit(x,labels)
    return {"model":clf,"training_seconds":perf_counter()-start,"parameters":int(sum(w.size for w in clf.coefs_)+sum(b.size for b in clf.intercepts_))}

def predict_ann(model,images):
    start=perf_counter(); x=np.asarray(images).reshape(len(images),-1); y=model["model"].predict(x)
    return y,perf_counter()-start
