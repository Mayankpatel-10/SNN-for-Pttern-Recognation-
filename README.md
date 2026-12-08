<div align="center">

# 🧠 Nengo SNN Pattern Recognition

**A local Windows research workbench and desktop application for simulating biologically grounded Spiking Neural Networks (LIF & AdaptiveLIF) on MNIST using [Nengo](https://www.nengo.ai/), paired with a supervised spike-count decoder and live neuronal playback.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Nengo](https://img.shields.io/badge/Nengo-4.0.0-00A6D6?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter%20%2B%20Matplotlib-2E7D32?style=for-the-badge)
![Platform](https://img.shields.io/badge/Platform-Windows%20CPU-0078D6?style=for-the-badge&logo=windows&logoColor=white)

</div>

---

## ✨ Overview

**Nengo SNN Pattern Recognition** combines genuine time-stepped spiking neuron simulations in **Nengo** with a clean, native **Tkinter** desktop interface and reproducible **CLI benchmarking tools**. Rather than faking spike traces or using static ANNs in disguise, every image is encoded into temporal currents, simulated step-by-step through Nengo `LIF` and `AdaptiveLIF` ensembles, probed for spikes and membrane potentials, and decoded by an explicitly separate regularized **Linear SVM** classifier.

### Key Highlights
- **Genuine Nengo Simulation:** Simulates 784 pixel-driven input LIF neurons, a configurable hidden population (`LIF` or `AdaptiveLIF`), and 10 output LIF neurons with `nengo.Simulator`.
- **Three Temporal Encoding Modes:** Switch between **Rate**, **Poisson** (stochastic, seeded), and **Latency** (time-to-first-pulse) encodings.
- **Interactive Desktop Workbench (`main.py`):** Load MNIST (with automatic local caching) or the offline `sklearn` Digits fallback, train models in background threads, upload custom digit images, and watch **recorded Nengo playback** of spike rasters, membrane voltages, and output population activity.
- **Matched LIF vs. ALIF Benchmarking:** Run paired, stratified experiments comparing `LIF` and `AdaptiveLIF` under identical network seeds, training splits, encodings, and decoders—complete with **95% paired bootstrap confidence intervals** and spike-count diagnostics.
- **Model Persistence & Reporting:** Save/load trained `.pkl` models with JSON config sidecars, inspect 10×10 confusion matrices, export structured JSON metrics, and generate local PDF experiment reports (`evaluation/report_generator.py`).

---

## 🏗️ System Architecture

Each 28×28 grayscale image is normalized to `[0, 1]`, converted into a time × 784 stimulus matrix, and propagated through fixed random synaptic projections inside Nengo. Hidden spike counts over the simulation window serve as the feature vector for the supervised linear SVM readout.

```mermaid
flowchart LR
    A["28×28 Grayscale Image<br/>Normalized [0, 1]"] --> B["Temporal Encoder<br/>Rate / Poisson / Latency"]
    B --> C["Input Layer<br/>784 Nengo LIF Neurons<br/>drive = 0.8 + 2.0 × encoded"]
    C -->|"Fixed Seeded Weights<br/>N(0, 2.5e-4)"| D["Hidden Layer<br/>N Configurable Neurons<br/>LIF or AdaptiveLIF"]
    D -->|"Fixed Seeded Weights<br/>N(0, 5e-4)"| E["Output Population<br/>10 Nengo LIF Neurons<br/>(Population Response Probe)"]
    D -->|"Spike Count Probe<br/>(counts per neuron)"| F["Regularized Linear SVM<br/>(C=2, probability=True)"]
    F --> G["Digit Prediction (0–9)<br/>& Class Probabilities"]
    D -->|"Voltage & Spike Probes"| H["Recorded Nengo Playback<br/>Raster + Membrane Voltage"]
```

---

## 🧬 Biological & Mathematical Method

### 1. Input Encoders (`core/spike_encoder.py`)
Given a flattened image $x \in [0, 1]^{784}$ simulated for duration $T$ with timestep $dt$ ($N = \text{round}(T / dt)$ steps):
- **Rate:** Constant drive $x$ repeated across all $N$ timesteps.
- **Poisson:** Reproducible Bernoulli event matrix sampled per step with firing probability $0.8 \cdot x_i$ using `np.random.default_rng(seed)`.
- **Latency:** Stronger pixel intensities drive earlier pulses at step $t_i = \lfloor (1 - x_i)(N - 1) \rfloor$.

### 2. Neuron Dynamics (`core/snn_model.py`, `core/simulator.py`)
- **Leaky Integrate-and-Fire (`nengo.LIF`):** Between spikes, the membrane potential evolves according to:
  $$\tau_{rc} \frac{dV}{dt} = J - V$$
  When $V$ reaches threshold, a spike is emitted and the neuron enters a refractory period $\tau_{\text{ref}}$.
- **Adaptive LIF (`nengo.AdaptiveLIF`):** Extends LIF with a spike-triggered adaptation state $n$ ($\tau_n = 0.1\,\text{s}$, $\text{inc}_n = 0.01$ in the network):
  $$\tau_n \frac{dn}{dt} = -n$$
  Each spike increments $n$ by $\text{inc}_n$, raising the effective firing threshold and producing spike-frequency adaptation.

### 3. Hybrid SNN + Linear Decoder (`training/trainer.py`)
- Nengo supplies **fixed-seed spiking reservoir/feature dynamics** (`simulate_features`).
- A linear `SVC(C=2, kernel="linear", probability=True)` is fitted exclusively on the hidden-neuron spike counts from the selected training split.
- Output LIF spike counts are probed and displayed alongside SVM probabilities for biological interpretability, without misrepresenting the fixed output layer as backprop-trained.

---

## 📁 Project Structure

```text
SNN-Pattern-Recognition-Nengo/
├── main.py                         # Desktop application entry point (Tkinter + TclError guard)
├── requirements.txt                # Pinned Nengo 4.0.0, NumPy, scikit-learn, Matplotlib, Pillow, pytest
├── pytest.ini                      # Pytest configuration (-p no:nengo, testpaths = tests)
├── assets/                         # Application icons (neurospike.ico, neurospike.svg)
├── core/
│   ├── spike_encoder.py            # Rate, Poisson, and Latency encoders
│   ├── simulator.py                # Single-neuron LIF / ALIF probe simulator
│   ├── snn_model.py                # 784 → Hidden (LIF/ALIF) → 10 Nengo network & probes
│   └── inference.py                # End-to-end Nengo trace capture + SVM prediction
├── data/
│   ├── dataset_loader.py           # MNIST loader (cached to dataset/cache/mnist.npz) + Digits fallback
│   └── preprocessing.py            # Custom image grayscale resize & background polarity heuristic
├── training/
│   ├── trainer.py                  # Batched Nengo simulation + Linear SVM training (with cancellation)
│   ├── model_manager.py            # Pickle model serialization under artifacts/models/
│   └── ann_baseline.py             # Conventional MLP baseline (kept separate from SNN pipeline)
├── evaluation/
│   ├── metrics.py                  # Accuracy, macro precision/recall/F1, per-class accuracy, confusion matrix
│   └── report_generator.py         # PDF report builder (ReportLab + Matplotlib confusion matrix)
├── experiments/
│   ├── neuron_comparison.py        # Paired stratified LIF vs. ALIF comparison + 95% bootstrap CIs
│   └── experiment_manager.py       # Local JSON/CSV experiment history manager
├── gui/
│   └── application.py              # Native Tkinter UI, background worker queue, and live playback plots
├── scripts/
│   ├── compare_lif_alif.py         # CLI tool for matched LIF vs. ALIF experiments
│   └── run_smoke_experiment.py     # Quick offline smoke benchmark using sklearn Digits
└── tests/
    ├── test_core.py                # Encoders, LIF/ALIF probes, Nengo spikes, training, persistence, metrics
    └── test_desktop.py             # Tkinter application entrypoint verification
```

---

## 🚀 Getting Started (Windows)

### Prerequisites
Install **Python 3.11** from [python.org](https://www.python.org/downloads/) with the **Tcl/Tk and IDLE** option enabled (required by Tkinter; Microsoft Store or stripped distributions may omit Tcl/Tk).

### Installation

```powershell
# 1. Clone the repository
git clone https://github.com/Mayankpatel-10/SNN-for-Pttern-Recognation-.git
cd SNN-for-Pttern-Recognation-

# 2. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Launch the Desktop GUI

```powershell
python main.py
```

---

## 🖥️ Using the Desktop Workbench

1. **Load Dataset:**
   - Click **Load MNIST** to fetch the official 60,000 train / 10,000 test split (requires internet once; cached locally at `dataset/cache/mnist.npz`).
   - If offline, click **Offline Digits fallback** to load `sklearn.datasets.load_digits` (8×8 images bilinearly resized to 28×28).
2. **Configure Experiment:**
   - **Neuron model:** `LIF` or `ALIF`
   - **Input encoding:** `Rate`, `Poisson`, or `Latency`
   - **Hidden neurons:** `10` – `256` (default `48`)
   - **Simulation seconds:** `0.02` – `0.20` s (default `0.05` s at `dt = 0.001` s)
   - **Training samples & Batch size:** Defaults `100` samples, batch size `10`
3. **Train or Compare:**
   - Click **Train** to simulate each training image in a background thread and fit the SVM decoder (summary written to `artifacts/results/latest_training.json`).
   - Click **Train and compare LIF / ALIF** to run a matched evaluation on both neuron models and write `artifacts/results/latest_comparison.json`.
4. **Save / Load Models:** Persist trained models to `artifacts/models/*.pkl` alongside a `.json` config file.
5. **Inspect Predictions & Recorded Playback:**
   - Browse test samples, pick a **Random test sample**, inspect the 20-image **Sample image grid**, or **Upload image** (`.png`, `.jpg`, `.jpeg`, `.bmp` — automatically resized and polarity-normalized).
   - Click **Run prediction** to animate recorded Nengo simulation playback across three synchronized plots:
     1. Hidden population spike raster
     2. Hidden neuron membrane voltage trace
     3. Output LIF spike counts vs. SVM class probabilities
6. **Evaluate:** Evaluate the first 100 test images or the full 10,000-image test set, inspect the 10×10 confusion matrix modal, and export metrics to `artifacts/results/latest_metrics.json`.

---

## 🧪 CLI Experiments & Benchmarks

### Quick Offline Smoke Test
Runs a fast paired LIF vs. ALIF benchmark on the offline `sklearn` Digits dataset (`50` train / `20` test, `40` hidden neurons, `40 ms`) and saves to `artifacts/results/smoke_comparison.json`:

```powershell
python scripts/run_smoke_experiment.py
```

### Matched LIF vs. ALIF Comparison (`scripts/compare_lif_alif.py`)
Runs both `LIF` and `ALIF` on identical stratified splits, network seeds, and decoders:

```powershell
# MNIST comparison
python scripts/compare_lif_alif.py --dataset mnist --train-samples 500 --test-samples 1000 --neurons 48 --duration 0.05 --seed 42

# Offline Digits comparison
python scripts/compare_lif_alif.py --dataset digits --train-samples 100 --test-samples 200
```

Available flags: `--dataset {mnist,digits}`, `--train-samples`, `--test-samples`, `--neurons`, `--duration`, `--dt`, `--encoding {Rate,Poisson,Latency}`, `--seed`, `--output`.

### Observed Benchmark Snapshot
From the saved local runs in `artifacts/results/`:
- **Paired MNIST Comparison** (`1,000` stratified training samples, `100` stratified test samples, `48` hidden neurons, `50 ms`, Rate encoding):
  - **LIF:** `83.0%` accuracy · `0.831` macro-F1 · `1,529.55` mean hidden spikes/image
  - **ALIF:** `85.0%` accuracy · `0.853` macro-F1 · `1,455.54` mean hidden spikes/image
  - **Paired Delta (ALIF − LIF):** `+2.0%` accuracy (`95%` bootstrap CI `[-1.0%, +6.0%]`), `82` both correct, `3` ALIF-only correct, `1` LIF-only correct
- **Saved Evaluation Subset** (`100` MNIST test images, `latest_metrics.json`):
  - **Accuracy:** `89.0%` · **Macro Precision:** `0.874` · **Macro Recall:** `0.902` · **Macro F1:** `0.880`

> **Scope Note:** Metrics depend on sample count, hidden population size, encoding, and simulation duration. Comparisons measure predictive accuracy and CPU simulation runtime—they do not make neuromorphic hardware energy-efficiency claims.

---

## ✅ Running Tests

```powershell
python -m pytest
```

Configured via [pytest.ini](file:///c:/Users/Mayank/Desktop/SNN-Pattern-Recognition-Nengo/pytest.ini) (`addopts = -p no:nengo`), the suite in `tests/` verifies:
- Deterministic shapes and reproducibility for `Rate`, `Poisson`, and `Latency` encoders
- Single-neuron `LIF` and `ALIF` membrane voltages, adaptation traces, and nonzero spiking
- End-to-end Nengo population simulation, SVM training, inference, and `.pkl` persistence
- Normalized local MNIST caching, custom image polarity preprocessing, evaluation metrics, and Tkinter entrypoint wiring
