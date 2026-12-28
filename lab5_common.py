"""Shared helpers for CSE480 Lab 5: data loading, seeding and plot style."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save figures to files, no window
import matplotlib.pyplot as plt

SEED = 42
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "legend.frameon": False,
    "lines.linewidth": 2,
})


def load_dataset(name):
    """Return (x_train, y_train, x_test, y_test) as raw uint8 arrays.

    Uses data/<name>.npz when it exists, otherwise downloads with Keras.
    """
    local = ROOT / "data" / f"{name}.npz"
    if local.exists():
        with np.load(local) as d:
            return d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    from tensorflow import keras
    (a, b), (c, d) = getattr(keras.datasets, name).load_data()
    return a, b, c, d


def stratified_subset(x, y, n, seed=SEED):
    """Pick n samples while keeping the class proportions."""
    from sklearn.model_selection import train_test_split
    if n is None or n >= len(x):
        return x, y
    idx, _ = train_test_split(np.arange(len(x)), train_size=n,
                              stratify=np.ravel(y), random_state=seed)
    return x[idx], y[idx]
