import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("evaluation.residual_plots")

def plot_residuals(y_true, y_pred, model_name="Model", save_path=None):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.1, s=1)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_title(f'{model_name} — Residuals vs Predicted')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Residual')

    # Residual histogram
    axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--')
    axes[1].set_title(f'{model_name} — Residual Distribution')
    axes[1].set_xlabel('Residual')
    axes[1].set_ylabel('Frequency')

    # Actual vs Predicted
    axes[2].scatter(y_true, y_pred, alpha=0.1, s=1)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[2].plot(lims, lims, 'r--', linewidth=2)
    axes[2].set_title(f'{model_name} — Actual vs Predicted')
    axes[2].set_xlabel('Actual Sales')
    axes[2].set_ylabel('Predicted Sales')

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        logger.info("Residual plots saved to %s", save_path)
    return fig
