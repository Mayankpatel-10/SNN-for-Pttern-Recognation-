"""Single biological neuron simulation using Nengo's neuron implementations."""
import numpy as np
import nengo

def simulate_neuron(neuron="LIF", current=1.5, duration=1., dt=.001, tau_rc=.02, tau_ref=.002, tau_n=1., inc_n=.01):
    if neuron not in ("LIF", "ALIF"): raise ValueError("neuron must be LIF or ALIF")
    if current < 0 or duration <= 0 or dt <= 0 or dt > duration or tau_rc <= 0 or tau_ref < 0 or tau_n <= 0 or inc_n < 0: raise ValueError("Invalid simulation parameter")
    neuron_type=(nengo.LIF(tau_rc=tau_rc,tau_ref=tau_ref) if neuron=="LIF" else nengo.AdaptiveLIF(tau_n=tau_n,inc_n=inc_n,tau_rc=tau_rc,tau_ref=tau_ref))
    with nengo.Network() as net:
        node=nengo.Node([current]); ens=nengo.Ensemble(1, dimensions=1, neuron_type=neuron_type)
        # Drive the single neuron's current directly; connecting through the
        # Ensemble representation would multiply the stimulus by a random encoder.
        nengo.Connection(node, ens.neurons, synapse=None)
        p_spikes=nengo.Probe(ens.neurons,"output"); p_voltage=nengo.Probe(ens.neurons,"voltage")
        p_adaptation=nengo.Probe(ens.neurons,"adaptation") if neuron=="ALIF" else None
    with nengo.Simulator(net, dt=dt, progress_bar=False) as sim: sim.run(duration)
    voltage=sim.data[p_voltage][:,0]
    adaptation=sim.data[p_adaptation][:,0] if p_adaptation is not None else np.zeros_like(voltage)
    spikes=sim.data[p_spikes][:,0]
    return {"time":sim.trange(),"spikes":spikes,"voltage":voltage,"adaptation":adaptation,"threshold":np.ones_like(voltage)+adaptation,"input":np.full_like(voltage,current)}
