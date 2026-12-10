"""EcoHolo-6G Phase 1, Week 3 — confusion-matrix helpers."""

from __future__ import annotations

import numpy as np


def confusion_matrix_dict(cm: np.ndarray, labels: list[str]) -> dict:
    """Confusion matrix as a nested dict {true: {pred: count}}."""
    return {labels[i]: {labels[j]: int(cm[i, j]) for j in range(len(labels))}
            for i in range(len(labels))}


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], path,
                          title: str = "Confusion matrix") -> None:
    """Save a labelled confusion-matrix figure (matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, label="points")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
