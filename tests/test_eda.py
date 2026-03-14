import os, sys
import pytest
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import matplotlib
matplotlib.use("Agg")

from utils.config import MERGED_CSV
from eda.sales_distribution import plot_sales_distribution, get_sales_stats
from eda.seasonality_analysis import analyze_seasonality, get_seasonality_stats
from eda.promotion_analysis import analyze_promotions, get_promo_stats

@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(MERGED_CSV, nrows=10000)
    return d[(d["Open"] == 1) & (d["Sales"] > 0)]

class TestSalesDistribution:
    def test_returns_figure(self, df):
        fig = plot_sales_distribution(df)
        assert fig is not None

    def test_stats_keys(self, df):
        stats = get_sales_stats(df)
        for k in ["mean", "std", "median", "skew"]:
            assert k in stats

class TestSeasonality:
    def test_returns_figure(self, df):
        fig, monthly = analyze_seasonality(df)
        assert fig is not None
        assert len(monthly) > 0

    def test_stats_has_peak(self, df):
        stats = get_seasonality_stats(df)
        assert 1 <= stats["peak_month"] <= 12
        assert 1 <= stats["low_month"] <= 12

class TestPromotion:
    def test_returns_figure(self, df):
        fig = analyze_promotions(df)
        assert fig is not None

    def test_promo_lift_positive(self, df):
        stats = get_promo_stats(df)
        assert stats["lift_pct"] > 0, "Promo should increase sales"
        assert stats["promo_avg"] > stats["no_promo_avg"]
