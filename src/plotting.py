"""Figure style and saving."""
import matplotlib

matplotlib.use("Agg")  # write files only, so the script never stops on a plot window

import matplotlib.pyplot as plt
import seaborn as sns

from .config import FIG_DIR


def setup_style():
    FIG_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind", font_scale=0.95)
    plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight"})


def save_fig(name):
    """Save the current figure to figures/<name>.png and .pdf, then close it."""
    for ext in ("png", "pdf"):
        plt.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close("all")


def plot_pred_vs_real(y_true, pred, title, name):
    """Predicted against real reach on log-log axes."""
    plt.figure(figsize=(5.5, 5))
    plt.scatter(y_true, pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "k--")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Real reach (log scale)")
    plt.ylabel("Predicted reach (log scale)")
    plt.title(title)
    save_fig(name)
