import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("feature_selection.correlation")

def compute_correlation(df: pd.DataFrame, target: str = "Sales") -> pd.DataFrame:
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    logger.info("Correlation matrix computed — %d features", len(corr))
    return corr

def get_top_correlations(df: pd.DataFrame, target: str = "Sales", n: int = 10) -> pd.Series:
    corr = compute_correlation(df)
    target_corr = corr[target].drop(target).abs().sort_values(ascending=False).head(n)
    logger.info("Top %d correlations with %s: %s", n, target, target_corr.index.tolist())
    return target_corr

def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = None):
    corr = compute_correlation(df)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, square=True, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        logger.info("Heatmap saved to %s", save_path)
    return fig

def drop_high_correlation(df: pd.DataFrame, threshold: float = 0.95, target: str = "Sales") -> pd.DataFrame:
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold) and c != target]
    logger.info("Dropping %d highly correlated features (threshold=%.2f): %s", len(to_drop), threshold, to_drop)
    return df.drop(columns=to_drop)
