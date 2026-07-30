"""
Make the training-curve figures for the report.

Reads output/logs/metrics.csv (written every epoch by train.py) and saves one
PNG per metric into output/plots/. Also saves a combined figure with all four.

Run AFTER training:
    python plot_metrics.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # no display needed (works on Kaggle / servers)
import matplotlib.pyplot as plt

from config import get_config


def read_metrics(metrics_path):
    """Read metrics.csv into lists. Returns a dict of column_name -> list."""
    epochs, train_loss, val_loss, val_bleu, val_syntax = [], [], [], [], []

    with open(metrics_path, newline="", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            val_bleu.append(float(row["val_bleu"]))
            val_syntax.append(float(row["val_syntax_validity"]))

    return {
        "epoch": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_bleu": val_bleu,
        "val_syntax_validity": val_syntax,
    }


def save_single_plot(epochs, values, title, ylabel, filename, plots_dir):
    """Save one metric-vs-epoch line plot."""
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, values, marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = Path(plots_dir) / filename
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def main():
    config = get_config()
    metrics_path = Path(config["log_dir"]) / "metrics.csv"
    plots_dir = Path(config["output_dir"]) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        print(f"ERROR: {metrics_path} not found. Run training first.")
        return

    data = read_metrics(metrics_path)
    epochs = data["epoch"]

    # --- Loss curves: train and validation on the same figure ----------------
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, data["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, data["val_loss"], marker="o", label="Validation Loss")
    plt.title("Training and Validation Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "loss_curves.png", dpi=150)
    plt.close()
    print(f"Saved {plots_dir / 'loss_curves.png'}")

    # --- Individual metric plots --------------------------------------------
    save_single_plot(epochs, data["train_loss"], "Train Loss vs Epoch",
                     "Train Loss", "train_loss.png", plots_dir)
    save_single_plot(epochs, data["val_loss"], "Validation Loss vs Epoch",
                     "Validation Loss", "val_loss.png", plots_dir)
    save_single_plot(epochs, data["val_bleu"], "Validation BLEU vs Epoch",
                     "BLEU", "val_bleu.png", plots_dir)
    save_single_plot(epochs, data["val_syntax_validity"], "SQL Syntax Validity vs Epoch",
                     "Syntax Validity (%)", "val_syntax_validity.png", plots_dir)

    # --- One combined 2x2 figure (handy single image for the report) ---------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(epochs, data["train_loss"], marker="o")
    axes[0, 0].set_title("Train Loss")
    axes[0, 1].plot(epochs, data["val_loss"], marker="o", color="orange")
    axes[0, 1].set_title("Validation Loss")
    axes[1, 0].plot(epochs, data["val_bleu"], marker="o", color="green")
    axes[1, 0].set_title("Validation BLEU")
    axes[1, 1].plot(epochs, data["val_syntax_validity"], marker="o", color="red")
    axes[1, 1].set_title("SQL Syntax Validity (%)")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Training Curves (50 epochs)", fontsize=14)
    fig.tight_layout()
    fig.savefig(plots_dir / "all_metrics.png", dpi=150)
    plt.close(fig)
    print(f"Saved {plots_dir / 'all_metrics.png'}")

    print(f"\nAll plots saved to {plots_dir}/")


if __name__ == "__main__":
    main()
