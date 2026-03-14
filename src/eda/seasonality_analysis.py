import pandas as pd
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

logger = get_logger("eda.seasonality")

def analyze_seasonality(df: pd.DataFrame, save_path: str = None):
    logger.info("Analyzing seasonality patterns")
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    monthly = df.groupby(["Year", "Month"])["Sales"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for year in sorted(monthly["Year"].unique()):
        ym = monthly[monthly["Year"] == year]
        axes[0].plot(ym["Month"], ym["Sales"], marker="o", label=str(year))
    axes[0].set_title("Monthly Average Sales by Year")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Avg Sales")
    axes[0].legend()
    dow = df.groupby("DayOfWeek")["Sales"].mean()
    axes[1].bar(dow.index, dow.values)
    axes[1].set_title("Average Sales by Day of Week")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Avg Sales")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        logger.info("Saved to %s", save_path)
    return fig, monthly

def get_seasonality_stats(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    monthly_avg = df.groupby("Month")["Sales"].mean()
    return {"peak_month": int(monthly_avg.idxmax()), "low_month": int(monthly_avg.idxmin()),
            "peak_avg": float(monthly_avg.max()), "low_avg": float(monthly_avg.min())}
