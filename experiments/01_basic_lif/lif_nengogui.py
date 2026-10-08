import nengo
import numpy as np

model = nengo.Network(label="LIF Pattern Recognition Demo")

with model:

    # Input sine wave
    input_signal = nengo.Node(
        lambda t: np.sin(2 * np.pi * 1.0 * t),
        label="Input Signal"
    )

    # LIF population
    neurons = nengo.Ensemble(
        n_neurons=100,
        dimensions=1,
        neuron_type=nengo.LIF(),
        label="LIF Neurons"
    )

    # Connect input to neurons
    nengo.Connection(
        input_signal,
        neurons
    )

    # Decoded output
    output = nengo.Node(
        size_in=1,
        label="Decoded Output"
    )

    nengo.Connection(
        neurons,
        output,
        synapse=0.01
    )

    # Probes
    input_probe = nengo.Probe(input_signal)

    output_probe = nengo.Probe(
        neurons,
        synapse=0.01
    )

    spike_probe = nengo.Probe(
        neurons.neurons
    )