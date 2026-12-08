"""Launch the minimal Tkinter MNIST SNN experiment tool."""
import tkinter as tk
from gui.application import main as run_application

if __name__ == "__main__":
    try:
        run_application()
    except tk.TclError as exc:
        raise SystemExit(
            "Tk could not start. Install standard Windows CPython with Tcl/Tk "
            "enabled (python.org installer), then recreate the virtual environment. "
            f"Details: {exc}"
        ) from exc
