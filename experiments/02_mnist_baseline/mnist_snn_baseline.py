import os
import time
import nengo
import numpy as np
import matplotlib.pyplot as plt


TRAIN_SAMPLES = 100
TEST_SAMPLES = 50

PRESENTATION_TIME = 0.1
MAX_CURRENT = 1.0

INPUT_NEURONS = 784
HIDDEN_NEURONS = 200

OUTPUT_NEURONS_PER_CLASS = 20
NUM_CLASSES = 10

LEARNING_RATE = 1e-3

RANDOM_SEED = 42


np.random.seed(RANDOM_SEED)


os.makedirs(
    "results/raw_results",
    exist_ok=True
)

os.makedirs(
    "results/figures",
    exist_ok=True
)


data = np.load(
    "data/processed/mnist_baseline.npz"
)


X_train = data["X_train"][:TRAIN_SAMPLES]
y_train = data["y_train"][:TRAIN_SAMPLES]

X_test = data["X_test"][:TEST_SAMPLES]
y_test = data["y_test"][:TEST_SAMPLES]


print("========================================")
print("MNIST SNN BASELINE")
print("========================================")
print("Training samples:", TRAIN_SAMPLES)
print("Testing samples :", TEST_SAMPLES)
print("Input neurons   :", INPUT_NEURONS)
print("Hidden neurons  :", HIDDEN_NEURONS)
print("Output classes  :", NUM_CLASSES)
print(
    "Output neurons/class:",
    OUTPUT_NEURONS_PER_CLASS
)
print("")


train_duration = (
    TRAIN_SAMPLES
    * PRESENTATION_TIME
)

test_duration = (
    TEST_SAMPLES
    * PRESENTATION_TIME
)

total_duration = (
    train_duration
    + test_duration
)


def train_image(t):

    index = int(
        t / PRESENTATION_TIME
    )

    if index >= TRAIN_SAMPLES:

        return np.zeros(
            INPUT_NEURONS
        )

    return (
        X_train[index]
        * MAX_CURRENT
    )


def test_image(t):

    if t < train_duration:

        return np.zeros(
            INPUT_NEURONS
        )

    index = int(
        (
            t - train_duration
        )
        / PRESENTATION_TIME
    )

    if index >= TEST_SAMPLES:

        return np.zeros(
            INPUT_NEURONS
        )

    return (
        X_test[index]
        * MAX_CURRENT
    )


def target_value(class_id):

    def target(t):

        index = int(
            t / PRESENTATION_TIME
        )

        if index >= TRAIN_SAMPLES:

            return 0.0

        if int(y_train[index]) == class_id:

            return 1.0

        return 0.0

    return target


model = nengo.Network(
    seed=RANDOM_SEED,
    label="MNIST SNN Baseline"
)


with model:

    train_input = nengo.Node(
        train_image,
        size_out=INPUT_NEURONS,
        label="Training Images"
    )


    test_input = nengo.Node(
        test_image,
        size_out=INPUT_NEURONS,
        label="Testing Images"
    )


    input_neurons = nengo.Ensemble(
        n_neurons=INPUT_NEURONS,
        dimensions=1,
        neuron_type=nengo.LIF(),
        intercepts=nengo.dists.Uniform(
            0.0,
            0.0
        ),
        max_rates=nengo.dists.Uniform(
            50,
            50
        ),
        encoders=np.ones(
            (
                INPUT_NEURONS,
                1
            )
        ),
        label="784 Input LIF"
    )


    nengo.Connection(
        train_input,
        input_neurons.neurons,
        transform=np.eye(
            INPUT_NEURONS
        ),
        synapse=None
    )


    nengo.Connection(
        test_input,
        input_neurons.neurons,
        transform=np.eye(
            INPUT_NEURONS
        ),
        synapse=None
    )


    hidden = nengo.Ensemble(
        n_neurons=HIDDEN_NEURONS,
        dimensions=1,
        neuron_type=nengo.LIF(),
        label="200 Hidden LIF"
    )


    input_to_hidden = np.random.normal(
        0.0,
        0.05,
        (
            HIDDEN_NEURONS,
            INPUT_NEURONS
        )
    )


    nengo.Connection(
        input_neurons.neurons,
        hidden.neurons,
        transform=input_to_hidden,
        synapse=0.005
    )


    output_populations = []

    learning_connections = []

    output_probes = []

    output_spike_probes = []


    for class_id in range(
        NUM_CLASSES
    ):

        output_class = nengo.Ensemble(
            n_neurons=OUTPUT_NEURONS_PER_CLASS,
            dimensions=1,
            neuron_type=nengo.LIF(),
            label=f"Class {class_id}"
        )


        output_populations.append(
            output_class
        )


        connection = nengo.Connection(
            hidden,
            output_class,
            synapse=0.01,
            learning_rule_type=nengo.PES(
                learning_rate=LEARNING_RATE
            )
        )


        learning_connections.append(
            connection
        )


        target = nengo.Node(
            target_value(class_id),
            size_out=1,
            label=f"Target {class_id}"
        )


        error = nengo.Ensemble(
            n_neurons=20,
            dimensions=1,
            neuron_type=nengo.LIF(),
            label=f"Error {class_id}"
        )


        nengo.Connection(
            output_class,
            error,
            synapse=0.01
        )


        nengo.Connection(
            target,
            error,
            transform=-1,
            synapse=0.01
        )


        nengo.Connection(
            error,
            connection.learning_rule,
            synapse=0.005
        )


        output_probes.append(
            nengo.Probe(
                output_class,
                synapse=0.01
            )
        )


        output_spike_probes.append(
            nengo.Probe(
                output_class.neurons
            )
        )


    input_spike_probe = nengo.Probe(
        input_neurons.neurons
    )


    hidden_spike_probe = nengo.Probe(
        hidden.neurons
    )


print("========================================")
print("Starting Nengo simulation...")
print(
    "Training duration:",
    train_duration
)
print(
    "Testing duration :",
    test_duration
)
print(
    "Total duration   :",
    total_duration
)
print("========================================")


start_time = time.perf_counter()


with nengo.Simulator(
    model,
    progress_bar=True
) as sim:

    sim.run(
        total_duration
    )


    input_spikes = np.array(
        sim.data[
            input_spike_probe
        ]
    )


    hidden_spikes = np.array(
        sim.data[
            hidden_spike_probe
        ]
    )


    output_data = []


    for probe in output_probes:

        output_data.append(
            np.array(
                sim.data[probe]
            )
        )


    output_spikes = []


    for probe in output_spike_probes:

        output_spikes.append(
            np.array(
                sim.data[probe]
            )
        )


elapsed_time = (
    time.perf_counter()
    - start_time
)


predictions = []

class_activity = []


for i in range(
    TEST_SAMPLES
):

    start = int(
        (
            train_duration
            + i * PRESENTATION_TIME
        )
        / sim.dt
    )


    end = int(
        (
            train_duration
            + (i + 1)
            * PRESENTATION_TIME
        )
        / sim.dt
    )


    scores = []


    for class_id in range(
        NUM_CLASSES
    ):

        score = np.mean(
            output_data[class_id][
                start:end
            ]
        )


        scores.append(
            score
        )


    scores = np.array(
        scores
    )


    prediction = int(
        np.argmax(scores)
    )


    predictions.append(
        prediction
    )


    class_activity.append(
        scores
    )


predictions = np.array(
    predictions
)


class_activity = np.array(
    class_activity
)


correct = np.sum(
    predictions == y_test
)


incorrect = (
    TEST_SAMPLES
    - correct
)


accuracy = (
    correct
    / TEST_SAMPLES
) * 100


total_input_spikes = int(
    np.sum(
        input_spikes > 0
    )
)


total_hidden_spikes = int(
    np.sum(
        hidden_spikes > 0
    )
)


total_output_spikes = 0


for spikes in output_spikes:

    total_output_spikes += int(
        np.sum(
            spikes > 0
        )
    )


print("")
print("========================================")
print("RESULTS")
print("========================================")
print(
    "Test samples :",
    TEST_SAMPLES
)
print(
    "Correct      :",
    correct
)
print(
    "Incorrect    :",
    incorrect
)
print(
    "Accuracy     :",
    round(
        accuracy,
        2
    ),
    "%"
)
print(
    "Simulation   :",
    round(
        elapsed_time,
        2
    ),
    "seconds"
)
print("")
print(
    "Input spikes :",
    total_input_spikes
)
print(
    "Hidden spikes:",
    total_hidden_spikes
)
print(
    "Output spikes:",
    total_output_spikes
)


print("")
print("First predictions:")
print("")


for i in range(
    min(
        20,
        TEST_SAMPLES
    )
):

    print(
        f"Image {i:3d} | "
        f"Actual: {y_test[i]} | "
        f"Predicted: {predictions[i]}"
    )


average_class_activity = np.mean(
    class_activity,
    axis=0
)


print("")
print(
    "Average output activity:"
)
print("")


for class_id in range(
    NUM_CLASSES
):

    print(
        f"Class {class_id}: "
        f"{average_class_activity[class_id]:.6f}"
    )


np.savez(
    "results/raw_results/mnist_snn_baseline.npz",
    predictions=predictions,
    actual=y_test,
    accuracy=accuracy,
    simulation_time=elapsed_time,
    input_spikes=total_input_spikes,
    hidden_spikes=total_hidden_spikes,
    output_spikes=total_output_spikes,
    output_activity=class_activity
)


plt.figure(
    figsize=(12, 5)
)


plt.plot(
    y_test,
    label="Actual"
)


plt.plot(
    predictions,
    label="Predicted"
)


plt.xlabel(
    "Test Sample"
)


plt.ylabel(
    "Digit"
)


plt.title(
    "MNIST SNN Baseline Predictions"
)


plt.legend()


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.savefig(
    "results/figures/mnist_snn_predictions.png",
    dpi=300
)


plt.show()


plt.figure(
    figsize=(10, 5)
)


plt.bar(
    np.arange(NUM_CLASSES),
    average_class_activity
)


plt.xlabel(
    "Digit Class"
)


plt.ylabel(
    "Average Output Activity"
)


plt.title(
    "SNN Output Activity by Class"
)


plt.xticks(
    np.arange(NUM_CLASSES)
)


plt.grid(
    True,
    axis="y",
    alpha=0.3
)


plt.tight_layout()


plt.savefig(
    "results/figures/mnist_snn_class_activity.png",
    dpi=300
)


plt.show()