"""Small native Tk UI for local MNIST SNN experiments."""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageOps, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from data.dataset_loader import load_mnist, load_data
from training.trainer import train_model
from training.model_manager import save_model, load_model
from core.inference import predict
from evaluation.metrics import evaluate
from experiments.neuron_comparison import compare_neurons

ROOT = Path(__file__).resolve().parents[1]


class Application:
    def __init__(self, root):
        self.root = root
        root.title("MNIST SNN Experiment (Nengo)")
        root.geometry("1120x800")
        self.events = queue.Queue()
        self.model = None
        self.last_metrics = None
        self.dataset = None
        self.images = self.labels = None
        self.test_images = self.test_labels = None
        self.selected = 0
        self.image_var = tk.StringVar(value="No image selected")
        self.status = tk.StringVar(value="Load MNIST or the offline Digits fallback.")
        self.neuron = tk.StringVar(value="LIF")
        self.encoding = tk.StringVar(value="Rate")
        self.neurons = tk.IntVar(value=48)
        self.duration = tk.DoubleVar(value=.05)
        self.count = tk.IntVar(value=100)
        self.batch = tk.IntVar(value=10)
        self.progress = tk.DoubleVar(value=0)
        self._build()
        root.after(60, self._poll)

    def _build(self):
        top = ttk.Frame(self.root, padding=8); top.pack(fill="x")
        ttk.Button(top, text="Load MNIST", command=self.load_dataset).pack(side="left")
        ttk.Button(top, text="Offline Digits fallback", command=self.load_fallback).pack(side="left", padx=5)
        self.dataset_text = ttk.Label(top, text="Dataset not loaded"); self.dataset_text.pack(side="left", padx=12)
        ttk.Button(top, text="Sample image grid", command=self.show_grid).pack(side="right")

        body = ttk.Frame(self.root, padding=8); body.pack(fill="both", expand=True)
        controls = ttk.LabelFrame(body, text="Experiment", padding=8); controls.pack(side="left", fill="y")
        ttk.Label(controls, text="Neuron model").pack(anchor="w")
        ttk.Combobox(controls, textvariable=self.neuron, values=("LIF", "ALIF"), state="readonly", width=18).pack(anchor="w", pady=(0,6))
        ttk.Label(controls, text="Input encoding").pack(anchor="w")
        ttk.Combobox(controls, textvariable=self.encoding, values=("Rate", "Poisson", "Latency"), state="readonly", width=18).pack(anchor="w", pady=(0,6))
        self._spin(controls, "Hidden neurons", self.neurons, 10, 256)
        self._spin(controls, "Simulation seconds", self.duration, .02, .2, .01)
        self._spin(controls, "Training samples", self.count, 2, 1000, 10)
        self._spin(controls, "Batch size", self.batch, 1, 100, 1)
        ttk.Button(controls, text="Train", command=self.train).pack(fill="x", pady=(10,3))
        ttk.Button(controls, text="Train and compare LIF / ALIF", command=self.train_compare).pack(fill="x", pady=3)
        ttk.Progressbar(controls, variable=self.progress, maximum=100).pack(fill="x")
        ttk.Button(controls, text="Save model", command=self.save).pack(fill="x", pady=3)
        ttk.Button(controls, text="Load model", command=self.open_model).pack(fill="x", pady=3)
        ttk.Separator(controls).pack(fill="x", pady=8)
        ttk.Button(controls, text="Previous sample", command=lambda: self.select(-1)).pack(fill="x", pady=2)
        ttk.Button(controls, text="Next sample", command=lambda: self.select(1)).pack(fill="x", pady=2)
        ttk.Button(controls, text="Random test sample", command=self.random_sample).pack(fill="x", pady=2)
        ttk.Button(controls, text="Upload image", command=self.upload).pack(fill="x", pady=2)
        ttk.Button(controls, text="Run prediction", command=self.run_prediction).pack(fill="x", pady=4)
        ttk.Button(controls, text="Evaluate test subset", command=self.evaluate_subset).pack(fill="x", pady=2)
        ttk.Button(controls, text="Evaluate full test set", command=lambda: self.evaluate_subset(full=True)).pack(fill="x", pady=2)
        ttk.Button(controls, text="Show confusion matrix", command=self.show_confusion).pack(fill="x", pady=2)
        self.status_label = ttk.Label(controls, textvariable=self.status, wraplength=205); self.status_label.pack(fill="x", pady=8)

        view = ttk.Frame(body); view.pack(side="left", fill="both", expand=True, padx=(10,0))
        info = ttk.Frame(view); info.pack(fill="x")
        self.image_label = ttk.Label(info, textvariable=self.image_var); self.image_label.pack(side="left", padx=4)
        self.actual_label = ttk.Label(info, text="Actual: —   Predicted: —", font=("Segoe UI", 12, "bold")); self.actual_label.pack(side="left", padx=20)
        self.metrics_label = ttk.Label(info, text="Results: —", justify="left"); self.metrics_label.pack(side="left", padx=10)
        fig = Figure(figsize=(8, 6), dpi=90)
        self.ax_raster = fig.add_subplot(311); self.ax_voltage = fig.add_subplot(312); self.ax_out = fig.add_subplot(313)
        self.ax_raster.set_title("Hidden population spikes (recorded Nengo playback)")
        self.ax_voltage.set_title("Hidden membrane voltage")
        self.ax_out.set_title("Output population activity and decoder class scores")
        self.canvas = FigureCanvasTkAgg(fig, master=view); self.canvas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def _spin(parent, title, var, lo, hi, step=1):
        ttk.Label(parent, text=title).pack(anchor="w")
        ttk.Spinbox(parent, textvariable=var, from_=lo, to=hi, increment=step, width=18).pack(anchor="w", pady=(0,6))

    def _background(self, work):
        def run():
            try: self.events.put(("done", work()))
            except Exception as exc: self.events.put(("error", str(exc)))
        threading.Thread(target=run, daemon=True).start()

    def load_dataset(self):
        self.status.set("Loading MNIST (first download may take a while)…")
        def work():
            return load_mnist()
        self._background(lambda: ("dataset", work()))

    def load_fallback(self):
        self.status.set("Loading offline sklearn Digits data…")
        def work():
            x, y, xt, yt, _ = load_data()
            # Resample the 8x8 fallback into the model's 28x28 input contract.
            def resize(a):
                return np.stack([np.asarray(Image.fromarray((v*255).astype("uint8")).resize((28,28), Image.Resampling.BILINEAR), dtype=np.float32)/255 for v in a])
            return (resize(x), y, resize(xt), yt)
        self._background(lambda: ("dataset", work()))

    def train(self):
        if self.images is None: return messagebox.showinfo("Dataset", "Load MNIST or the offline Digits fallback first.")
        n = min(int(self.count.get()), len(self.images))
        indices = np.random.default_rng(7).choice(len(self.images), n, replace=False)
        self.progress.set(0); self.status.set(f"Simulating {n} training images…")
        cfg = (self.neuron.get(), self.encoding.get(), int(self.neurons.get()), float(self.duration.get()))
        def work():
            return train_model(self.images[indices], self.labels[indices], *cfg, batch_size=int(self.batch.get()),
                               progress=lambda p: self.events.put(("progress", p)))
        self._background(lambda: ("model", work()))

    def train_compare(self):
        if self.images is None or self.test_images is None:
            return messagebox.showinfo("Dataset", "Load MNIST or the offline Digits fallback first.")
        n_train = min(int(self.count.get()), len(self.images))
        n_test = min(100, len(self.test_images))
        train_idx = np.random.default_rng(7).choice(len(self.images), n_train, replace=False)
        self.progress.set(0)
        self.status.set(f"Training LIF and ALIF on {n_train} images; evaluating {n_test} test images…")
        cfg = dict(encoding=self.encoding.get(), n_neurons=int(self.neurons.get()),
                   duration=float(self.duration.get()), test_limit=n_test,
                   train_limit=n_train)
        def work():
            result = compare_neurons(self.images[train_idx], self.labels[train_idx],
                                     self.test_images, self.test_labels, **cfg)
            return result
        self._background(lambda: ("comparison", work()))

    def save(self):
        if self.model is None: return messagebox.showinfo("Model", "Train or load a model first.")
        path = filedialog.asksaveasfilename(defaultextension=".pkl", initialdir=ROOT/"artifacts"/"models", filetypes=[("SNN model", "*.pkl")])
        if path:
            save_model(self.model, path)
            Path(path).with_suffix(".json").write_text(json.dumps(self.model["config"], indent=2), encoding="utf-8")
            self.status.set(f"Saved {Path(path).name}")

    def open_model(self):
        path = filedialog.askopenfilename(initialdir=ROOT/"artifacts"/"models", filetypes=[("SNN model", "*.pkl")])
        if path:
            try:
                self.model = load_model(path); c=self.model["config"]
                self.neuron.set(c["neuron"]); self.encoding.set(c["encoding"]); self.neurons.set(c["n_neurons"]); self.duration.set(c["duration"]); self.batch.set(c.get("batch_size",10))
                self.status.set(f"Loaded {Path(path).name}")
            except Exception as exc: messagebox.showerror("Load model", str(exc))

    def select(self, offset):
        if self.test_images is None: return
        self.selected = (self.selected + offset) % len(self.test_images); self._show_image(self.test_images[self.selected])
        self.image_var.set(f"Test sample {self.selected} (label {self.test_labels[self.selected]})")
        self.actual_label.configure(text=f"Actual: {self.test_labels[self.selected]}   Predicted: —")

    def random_sample(self):
        if self.test_images is not None:
            self.selected = int(np.random.randint(len(self.test_images))); self.select(0)

    def show_grid(self):
        if self.test_images is None: return messagebox.showinfo("Samples", "Load a dataset first.")
        win=tk.Toplevel(self.root); win.title("MNIST test samples"); win.transient(self.root)
        for i in range(20):
            idx=(i*max(1,len(self.test_images)//20))%len(self.test_images)
            img=Image.fromarray(np.uint8(np.clip(self.test_images[idx],0,1)*255)).resize((72,72),Image.Resampling.NEAREST)
            photo=ImageTk.PhotoImage(img); label=ttk.Label(win,image=photo,text=str(int(self.test_labels[idx])),compound="top")
            label.image=photo; label.grid(row=i//5,column=i%5,padx=5,pady=5)

    def _show_image(self, image):
        bitmap = Image.fromarray(np.uint8(np.clip(image,0,1)*255)).resize((140,140), Image.Resampling.NEAREST)
        self._photo = ImageTk.PhotoImage(bitmap); self.image_label.configure(image=self._photo, text="")

    def upload(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            image = ImageOps.grayscale(Image.open(path)).resize((28,28), Image.Resampling.LANCZOS)
            a=np.asarray(image,dtype=np.float32)/255
            border=np.concatenate((a[0],a[-1],a[1:-1,0],a[1:-1,-1]))
            if border.mean()>a.mean(): a=1-a
            self.custom_image=np.clip(a,0,1); self._show_image(self.custom_image); self.image_var.set(Path(path).name)

    def run_prediction(self):
        if self.model is None: return messagebox.showinfo("Model", "Train or load a model first.")
        if hasattr(self,"custom_image"): image=self.custom_image; actual="unknown"
        elif self.test_images is not None: image=self.test_images[self.selected]; actual=str(int(self.test_labels[self.selected]))
        else: return messagebox.showinfo("Image", "Load a dataset or upload an image first.")
        self.status.set("Running Nengo simulation…")
        self._background(lambda: ("prediction", (predict(self.model,image), actual)))

    def _play(self, result, actual):
        spikes=result["spikes"]; voltage=result["voltage"]; times=result["times"]
        event_steps, event_neurons=np.nonzero(spikes)
        self.ax_raster.clear(); self.ax_voltage.clear(); self.ax_out.clear()
        self.ax_raster.set_title("Hidden spikes — recorded Nengo simulation playback")
        self.ax_voltage.set_title("Hidden membrane voltage (V)")
        self.ax_out.set_title("Output neuron spike counts and trained decoder scores")
        self.ax_raster.set_ylabel("Neuron"); self.ax_voltage.set_ylabel("Neuron 0 (V)"); self.ax_out.set_ylabel("Score")
        self.ax_raster.set_xlim(0, times[-1] if len(times) else 1); self.ax_raster.set_ylim(-1, spikes.shape[1])
        dots,=self.ax_raster.plot([],[],"k.",markersize=2)
        line,=self.ax_voltage.plot([],[],lw=1)
        self.ax_voltage.set_xlim(0,times[-1]); self.ax_voltage.set_ylim(float(np.min(voltage[:,0]))-.05,float(np.max(voltage[:,0]))+.05)
        output=np.sum(result["output_spikes"]!=0,axis=0)
        scores=result["scores"]
        self.ax_out.bar(np.arange(10)-.18,output,width=.36,label="output spikes")
        self.ax_out.bar(np.arange(10)+.18,scores,width=.36,label="SVM score")
        self.ax_out.set_xticks(range(10)); self.ax_out.legend(fontsize=8)
        self.canvas.draw_idle()
        self.actual_label.configure(text=f"Actual: {actual}   Predicted: {result['prediction']}")
        self.status.set(f"Recorded simulation: {times[-1]:.3f}s; inference {result['inference_seconds']:.2f}s")
        # Playback uses recorded Nengo data indexed by simulation time.
        stride=max(1,len(times)//50)
        def frame(k=1):
            end=min(k*stride,len(times)); mask=event_steps<end
            dots.set_data(event_steps[mask]*self.model["config"]["dt"],event_neurons[mask])
            line.set_data(times[:end],voltage[:end,0]); self.canvas.draw_idle()
            if end<len(times): self.root.after(30,lambda:frame(k+1))
        frame()

    def evaluate_subset(self, full=False):
        if self.model is None or self.test_images is None: return messagebox.showinfo("Evaluation", "Load data and a trained model first.")
        n=len(self.test_images) if full else min(100,int(self.count.get()),len(self.test_images))
        idx=np.arange(n)
        self.status.set(f"Evaluating {n} test images…")
        def work():
            from core.inference import predict
            preds=[]
            for i in idx:
                preds.append(predict(self.model,self.test_images[i])["prediction"])
                self.events.put(("progress",(i+1)/n))
            return evaluate(self.test_labels[idx],preds)
        self._background(lambda: ("evaluation",work()))

    def show_confusion(self):
        if self.last_metrics is None: return messagebox.showinfo("Confusion matrix", "Evaluate a test subset first.")
        win=tk.Toplevel(self.root); win.title("Confusion matrix"); win.transient(self.root)
        ttk.Label(win,text="Actual ↓ / Predicted →").grid(row=0,column=0,columnspan=11)
        for j in range(10): ttk.Label(win,text=str(j),width=5).grid(row=1,column=j+1)
        for i,row in enumerate(self.last_metrics["confusion_matrix"]):
            ttk.Label(win,text=str(i),width=5).grid(row=i+2,column=0)
            for j,value in enumerate(row): ttk.Label(win,text=str(value),width=5).grid(row=i+2,column=j+1)

    def _poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=="progress": self.progress.set(value*100)
                elif kind=="error": self.status.set("Error: "+value); messagebox.showerror("Experiment error",value)
                elif kind=="done":
                    action,payload=value
                    if action=="dataset":
                        self.images,self.labels,self.test_images,self.test_labels=payload
                        self.dataset_text.configure(text=f"Train {len(self.images):,} / Test {len(self.test_images):,} — 28×28 grayscale")
                        self.selected=0; self.select(0); self.status.set("Dataset loaded. Choose settings and train.")
                    elif action=="model":
                        self.model=payload; self.progress.set(100); self.status.set(f"Trained on {payload['training_samples']} samples in {payload['training_seconds']:.1f}s")
                        self.metrics_label.configure(text=f"Training accuracy {payload['training_accuracy']:.3f}\nTraining time {payload['training_seconds']:.1f}s")
                        result_dir=ROOT/"artifacts"/"results"; result_dir.mkdir(parents=True,exist_ok=True)
                        summary={k:v for k,v in payload.items() if k!="decoder"}
                        (result_dir/"latest_training.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
                    elif action=="prediction": self._play(*payload)
                    elif action=="comparison":
                        self.progress.set(100)
                        summaries = payload["models"]
                        display = []
                        for name in ("LIF", "ALIF"):
                            metrics = summaries[name]
                            display.append(
                                f"{name} test metrics\n"
                                f"Accuracy {metrics['accuracy']:.3f}  "
                                f"Macro precision {metrics['precision']:.3f}\n"
                                f"Macro recall {metrics['recall']:.3f}  "
                                f"Macro F1 {metrics['f1']:.3f}"
                            )
                        self.metrics_label.configure(text="\n\n".join(display))
                        result_dir=ROOT/"artifacts"/"results"; result_dir.mkdir(parents=True,exist_ok=True)
                        (result_dir/"latest_comparison.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
                        self.status.set("LIF and ALIF comparison complete; metrics saved to artifacts/results/latest_comparison.json")
                    elif action=="evaluation":
                        self.last_metrics=payload
                        per_class=" ".join(f"{i}:{v:.2f}" for i,v in enumerate(payload["per_class_accuracy"]))
                        self.metrics_label.configure(text=f"Accuracy {payload['accuracy']:.3f}\nPrecision {payload['precision']:.3f}\nRecall {payload['recall']:.3f}\nF1 {payload['f1']:.3f}\nClass accuracy {per_class}")
                        result_dir=ROOT/"artifacts"/"results"; result_dir.mkdir(parents=True,exist_ok=True)
                        (result_dir/"latest_metrics.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
                        self.status.set("Evaluation complete; metrics saved to artifacts/results/latest_metrics.json")
        except queue.Empty: pass
        self.root.after(60,self._poll)


def main():
    root=tk.Tk(); Application(root); root.mainloop()

