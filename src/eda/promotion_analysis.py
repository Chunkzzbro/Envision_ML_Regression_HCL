import pandas as pd
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

logger = get_logger("eda.promotion")

def analyze_promotions(df: pd.DataFrame, save_path: str = None):
    logger.info("Analyzing promotion impact")
    promo_sales = df.groupby("Promo")["Sales"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(["No Promo", "Promo"], promo_sales.values)
    axes[0].set_title("Average Sales: Promo vs No Promo")
    axes[0].set_ylabel("Avg Sales")
    df.boxplot(column="Sales", by="Promo", ax=axes[1])
    axes[1].set_title("Sales Distribution by Promo")
    plt.suptitle("")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        logger.info("Saved to %s", save_path)
    return fig

def get_promo_stats(df: pd.DataFrame) -> dict:
    promo = df[df["Promo"] == 1]["Sales"]
    no_promo = df[df["Promo"] == 0]["Sales"]
    lift = (promo.mean() - no_promo.mean()) / no_promo.mean() * 100
    logger.info("Promo lift: %.1f%% (promo_avg=%.1f, no_promo_avg=%.1f)", lift, promo.mean(), no_promo.mean())
    return {"promo_avg": float(promo.mean()), "no_promo_avg": float(no_promo.mean()), "lift_pct": float(lift)}
