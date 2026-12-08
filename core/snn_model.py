"""Nengo SNN feature extraction: pixel-driven input LIFs and hidden LIF/ALIFs."""
from __future__ import annotations

import numpy as np
import nengo

from core.spike_encoder import encode


def simulate_features(image, neuron="LIF", encoding="Rate", n_neurons=80,
                      duration=.1, dt=.001, seed=0, capture=False):
    """Run a genuine Nengo simulation and return hidden spike counts and traces.

    Pixel values drive 784 input LIF neurons. Their spikes project through a
    fixed random connectivity matrix to a configurable hidden population. The
    trained sklearn decoder learns from the resulting hidden spike counts.
    """
    if neuron not in ("LIF", "ALIF"):
        raise ValueError("neuron must be LIF or ALIF")
    if encoding not in ("Rate", "Poisson", "Latency"):
        raise ValueError("Unknown encoding")
    if not 1 <= int(n_neurons) <= 1000:
        raise ValueError("n_neurons must be between 1 and 1000")
    if duration <= 0 or dt <= 0 or dt > duration:
        raise ValueError("duration and dt must be positive, with dt <= duration")
    x = np.asarray(image, dtype=float).reshape(-1)
    if x.size != 784 or not np.isfinite(x).all():
        raise ValueError("Expected one finite 28x28 image")
    x = np.clip(x, 0, 1)
    encoded = encode(x, encoding, seed, duration, dt)
    steps = encoded.shape[0]
    # Image brightness controls input firing drive; fixed weights make the
    # feature transform stable between training and inference.
    current = 0.8 + encoded * 2.0
    drive = np.zeros((steps, 784), dtype=np.float32)
    drive[:] = current
    rng = np.random.default_rng(seed)
    # Nengo spike probes emit 1/dt at each event. Scale direct neuron-to-neuron
    # weights accordingly to avoid saturating the downstream population.
    weights = rng.normal(0.0, 2.5e-4, size=(int(n_neurons), 784)).astype(np.float32)
    hidden_type = nengo.LIF() if neuron == "LIF" else nengo.AdaptiveLIF(tau_n=.1, inc_n=.01)
    with nengo.Network(seed=seed) as net:
        stimulus = nengo.Node(lambda t: drive[min(int(t / dt), steps - 1)])
        inputs = nengo.Ensemble(784, dimensions=1, neuron_type=nengo.LIF(),
                                max_rates=nengo.dists.Choice([100]), seed=seed)
        hidden = nengo.Ensemble(int(n_neurons), dimensions=1, neuron_type=hidden_type,
                                max_rates=nengo.dists.Choice([100]), seed=seed + 1)
        output = nengo.Ensemble(10, dimensions=1, neuron_type=nengo.LIF(),
                                max_rates=nengo.dists.Choice([100]), seed=seed + 2)
        nengo.Connection(stimulus, inputs.neurons, transform=np.eye(784), synapse=None)
        nengo.Connection(inputs.neurons, hidden.neurons, transform=weights, synapse=None)
        output_weights = rng.normal(0.0, 5e-4, size=(10, int(n_neurons))).astype(np.float32)
        nengo.Connection(hidden.neurons, output.neurons, transform=output_weights, synapse=None)
        p_spikes = nengo.Probe(hidden.neurons, "output")
        p_voltage = nengo.Probe(hidden.neurons, "voltage") if capture else None
        p_input = nengo.Probe(inputs.neurons, "output") if capture else None
        p_output = nengo.Probe(output.neurons, "output") if capture else None
    with nengo.Simulator(net, dt=dt, progress_bar=False) as sim:
        sim.run(duration)
        spikes = sim.data[p_spikes].copy()
        times = sim.trange().copy()
        result = {"spikes": spikes, "times": times}
        if capture:
            result["voltage"] = sim.data[p_voltage].copy()
            result["input_spikes"] = sim.data[p_input].copy()
            result["output_spikes"] = sim.data[p_output].copy()
    counts = np.count_nonzero(spikes, axis=0)
    return (counts, result) if capture else (counts, spikes)
