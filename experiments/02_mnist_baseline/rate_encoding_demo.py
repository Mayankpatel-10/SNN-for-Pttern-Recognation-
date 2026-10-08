import nengo
import numpy as np


# --------------------------------------------------
# Load MNIST
# --------------------------------------------------

data = np.load("data/processed/mnist_baseline.npz")

X_train = data["X_train"]
y_train = data["y_train"]

image = X_train[0]
label = y_train[0]

print("Actual digit:", label)
print("Image shape:", image.shape)
print("Pixel range:", image.min(), "to", image.max())


# --------------------------------------------------
# Spike-rate configuration
# --------------------------------------------------

MAX_RATE = 100.0


# --------------------------------------------------
# Nengo model
# --------------------------------------------------

with nengo.Network(label="MNIST Rate Encoding Demo") as model:

    # Each pixel becomes the input to one neuron.
    # Pixel intensity controls the input current.
    image_input = nengo.Node(
        lambda t: image * MAX_RATE,
        size_out=784,
        label="MNIST Pixel Input"
    )

    # 784 LIF neurons
    input_neurons = nengo.Ensemble(
        n_neurons=784,
        dimensions=1,
        neuron_type=nengo.LIF(),
        label="784 LIF Input Neurons"
    )

    # Connect every pixel to one LIF neuron
    nengo.Connection(
        image_input,
        input_neurons.neurons,
        synapse=None
    )

    # Record spikes
    spike_probe = nengo.Probe(
        input_neurons.neurons
    )


# --------------------------------------------------
# Run simulation
# --------------------------------------------------

print("\nStarting Nengo simulation...")

with nengo.Simulator(model) as sim:

    sim.run(0.1)

print("Simulation finished.")

print("\nSimulation duration:", sim.time)
print("Total spikes:", np.sum(sim.data[spike_probe] > 0))