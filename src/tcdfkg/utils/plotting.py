"""Utility helpers for visualising training history."""

from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib

# Use a non-interactive backend so that scripts can run in headless environments.
matplotlib.use("Agg")  # type: ignore
import matplotlib.pyplot as plt


def _to_list(values: Optional[Iterable[float]]) -> Sequence[float]:
    if values is None:
        return []
    if isinstance(values, Sequence):
        return list(values)
    return [float(v) for v in values]


def plot_loss_curves(
    train_losses: Iterable[float],
    val_losses: Optional[Iterable[float]] = None,
    save_path: str = "loss_curve.png",
    title: str = "Training history",
    ylabel: str = "Loss",
) -> str:
    """Plot and save training/validation loss curves.

    Parameters
    ----------
    train_losses:
        Iterable containing the training loss values for each epoch.
    val_losses:
        Iterable containing validation losses. Can be ``None`` if validation is
        unavailable. Any ``None`` values inside the iterable are filtered out.
    save_path:
        Where to save the generated figure. Parent directories are created
        automatically.
    title:
        Title of the plot.
    ylabel:
        Label for the y-axis.

    Returns
    -------
    str
        The path to the saved figure for convenience.
    """

    train_series = _to_list(train_losses)
    if not train_series:
        raise ValueError("At least one training loss value is required to plot the curve")

    val_series = [v for v in _to_list(val_losses) if v is not None]

    epochs = range(1, len(train_series) + 1)

    plt.figure(figsize=(6.4, 4.8))
    plt.plot(epochs, train_series, label="Training", marker="o")
    if val_series:
        # Align epoch indices with the available validation points.
        val_epochs = range(1, len(val_series) + 1)
        plt.plot(val_epochs, val_series, label="Validation", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    if val_series:
        plt.legend()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return save_path


__all__ = ["plot_loss_curves"]
