from time import perf_counter
from core.snn_model import simulate_features

def predict(model, image):
    c=model["config"]; t=perf_counter()
    features,trace=simulate_features(image,c["neuron"],c["encoding"],c["n_neurons"],c["duration"],c["dt"],c["seed"],capture=True)
    scores=model["decoder"].predict_proba([features])[0]
    return {"prediction":int(model["decoder"].classes_[scores.argmax()]),"classes":model["decoder"].classes_.tolist(),"scores":scores,"spikes":trace["spikes"],"times":trace["times"],"voltage":trace["voltage"],"input_spikes":trace["input_spikes"],"output_spikes":trace["output_spikes"],"inference_seconds":perf_counter()-t}
