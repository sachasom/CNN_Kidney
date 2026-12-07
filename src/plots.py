"""Plots used in several notebooks."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CLASSES


def plot_history(run_dir, title=None):
    """Loss / accuracy / macro F1 curves, train and validation (like in the labs)."""
    h = pd.read_csv(Path(run_dir) / "history.csv")
    epochs = h["epoch"] + 1
    plt.figure(figsize=(14, 3.8))
    for k, metric in enumerate(["loss", "accuracy", "f1"]):
        plt.subplot(1, 3, k + 1)
        plt.plot(epochs, h[metric], label="train")
        plt.plot(epochs, h[f"val_{metric}"], label="validation")
        plt.title(metric if metric != "f1" else "macro F1")
        plt.xlabel("epoch")
        plt.legend()
    plt.suptitle(title or Path(run_dir).name)
    plt.tight_layout()
    plt.show()


def plot_confusion(matrix, title="Confusion matrix"):
    """Rows = true class, columns = predicted class. Color = % of the row (so the recall on the diagonal)."""
    m = np.asarray(matrix, dtype=float)
    pct = m / m.sum(axis=1, keepdims=True)
    plt.figure(figsize=(5, 4.3))
    plt.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            plt.text(j, i, f"{pct[i, j]:.0%}\n({int(m[i, j])})", ha="center", va="center",
                     color="white" if pct[i, j] > 0.5 else "black", fontsize=9)
    plt.xticks(range(len(CLASSES)), CLASSES)
    plt.yticks(range(len(CLASSES)), CLASSES)
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def show_images(images, titles, ncols=6, size=2.2):
    """Shows a list of grayscale images, each with a title."""
    nrows = int(np.ceil(len(images) / ncols))
    plt.figure(figsize=(size * ncols, size * nrows + 0.4))
    for k, (img, t) in enumerate(zip(images, titles)):
        plt.subplot(nrows, ncols, k + 1)
        plt.imshow(np.squeeze(np.asarray(img)), cmap="gray")
        plt.title(t, fontsize=8)
        plt.axis("off")
    plt.tight_layout()
    plt.show()
