import nengo
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider


DT = 0.001
WINDOW = 2.0

INITIAL_NEURONS = 50

AMPLITUDE = 1.0
FREQUENCY = 1.0


def create_network(n_neurons):

    with nengo.Network(label="Live LIF SNN") as model:

        input_node = nengo.Node(
            lambda t: [
                AMPLITUDE *
                np.sin(
                    2 * np.pi *
                    FREQUENCY *
                    t
                )
            ]
        )

        neurons = nengo.Ensemble(
            n_neurons=n_neurons,
            dimensions=1,
            neuron_type=nengo.LIF(
                tau_rc=0.02,
                tau_ref=0.002
            )
        )

        nengo.Connection(
            input_node,
            neurons
        )

        output = nengo.Node(
            size_in=1
        )

        nengo.Connection(
            neurons,
            output,
            synapse=0.01
        )

        input_probe = nengo.Probe(
            input_node
        )

        output_probe = nengo.Probe(
            output
        )

        spike_probe = nengo.Probe(
            neurons.neurons
        )

    return (
        model,
        input_probe,
        output_probe,
        spike_probe
    )


current_neurons = INITIAL_NEURONS

model, input_probe, output_probe, spike_probe = (
    create_network(current_neurons)
)

sim = nengo.Simulator(
    model,
    dt=DT,
    progress_bar=False
)


fig, axes = plt.subplots(
    2,
    1,
    figsize=(11, 8)
)

plt.subplots_adjust(
    bottom=0.20,
    hspace=0.40
)

fig.suptitle(
    "LIVE Spiking Neural Network - LIF",
    fontsize=16,
    fontweight="bold"
)


ax_input = axes[0]

input_line, = ax_input.plot(
    [],
    [],
    linewidth=2
)

ax_input.set_title(
    "Input Sine Wave"
)

ax_input.set_xlabel(
    "Time (seconds)"
)

ax_input.set_ylabel(
    "Amplitude"
)

ax_input.set_xlim(
    0,
    WINDOW
)

ax_input.set_ylim(
    -1.2,
    1.2
)

ax_input.grid(
    True,
    alpha=0.3
)


ax_output = axes[1]

output_line, = ax_output.plot(
    [],
    [],
    linewidth=2
)

ax_output.set_title(
    "Decoded LIF Population Output"
)

ax_output.set_xlabel(
    "Time (seconds)"
)

ax_output.set_ylabel(
    "Neural Output"
)

ax_output.set_xlim(
    0,
    WINDOW
)

ax_output.set_ylim(
    -1.5,
    1.5
)

ax_output.grid(
    True,
    alpha=0.3
)


slider_ax = plt.axes(
    [0.20, 0.07, 0.60, 0.035]
)

neuron_slider = Slider(
    slider_ax,
    "Number of LIF Neurons",
    5,
    7000,
    valinit=INITIAL_NEURONS,
    valstep=5
)


info = fig.text(
    0.5,
    0.02,
    f"LIF Neurons: {INITIAL_NEURONS}",
    ha="center",
    fontsize=11
)


def rebuild_network(n_neurons):

    global sim
    global model
    global input_probe
    global output_probe
    global spike_probe
    global current_neurons

    sim.close()

    (
        model,
        input_probe,
        output_probe,
        spike_probe
    ) = create_network(
        int(n_neurons)
    )

    sim = nengo.Simulator(
        model,
        dt=DT,
        progress_bar=False
    )

    current_neurons = int(n_neurons)

    info.set_text(
        f"LIF Neurons: {current_neurons}"
    )


def neuron_changed(value):

    n_neurons = int(value)

    rebuild_network(
        n_neurons
    )


neuron_slider.on_changed(
    neuron_changed
)


def update(frame):

    sim.run_steps(
        20
    )

    input_data = sim.data[
        input_probe
    ]

    output_data = sim.data[
        output_probe
    ]

    max_points = int(
        WINDOW / DT
    )

    input_data = input_data[-max_points:]

    output_data = output_data[-max_points:]

    time = np.arange(
        len(input_data)
    ) * DT

    input_line.set_data(
        time,
        input_data[:, 0]
    )

    output_line.set_data(
        time,
        output_data[:, 0]
    )

    if len(output_data) > 0:

        maximum = max(
            1.0,
            np.max(
                np.abs(
                    output_data[:, 0]
                )
            ) * 1.2
        )

        ax_output.set_ylim(
            -maximum,
            maximum
        )

    return (
        input_line,
        output_line
    )


animation = FuncAnimation(
    fig,
    update,
    interval=20,
    blit=False,
    cache_frame_data=False
)

plt.show()

sim.close()