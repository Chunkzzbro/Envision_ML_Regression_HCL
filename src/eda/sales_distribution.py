import pandas as pd
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

logger = get_logger("eda.sales_distribution")

def plot_sales_distribution(df: pd.DataFrame, save_path: str = None):
    logger.info("Generating sales distribution plot")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["Sales"], bins=50, edgecolor="black")
    axes[0].set_title("Sales Distribution")
    axes[0].set_xlabel("Sales")
    axes[0].set_ylabel("Frequency")
    df.boxplot(column="Sales", by="DayOfWeek", ax=axes[1])
    axes[1].set_title("Sales by Day of Week")
    axes[1].set_xlabel("Day of Week")
    plt.suptitle("")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        logger.info("Saved to %s", save_path)
    return fig

def get_sales_stats(df: pd.DataFrame) -> dict:
    stats = df["Sales"].describe().to_dict()
    stats["median"] = df["Sales"].median()
    stats["skew"] = df["Sales"].skew()
    logger.info("Sales stats: mean=%.1f, median=%.1f, std=%.1f", stats["mean"], stats["median"], stats["std"])
    return stats
