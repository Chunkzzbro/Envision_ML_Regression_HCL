import os, sys
import pytest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from evaluation.rmse import compute_rmse
from evaluation.mae import compute_mae
from evaluation.r2_score import compute_r2
from evaluation.residual_plots import plot_residuals

y_true = np.array([100, 200, 300, 400, 500])
y_pred = np.array([110, 190, 310, 390, 510])

class TestRMSE:
    def test_perfect(self):
        assert compute_rmse([1,2,3], [1,2,3]) == 0.0
    def test_known_value(self):
        assert abs(compute_rmse(y_true, y_pred) - 10.0) < 0.01

class TestMAE:
    def test_perfect(self):
        assert compute_mae([1,2,3], [1,2,3]) == 0.0
    def test_known_value(self):
        assert abs(compute_mae(y_true, y_pred) - 10.0) < 0.01

class TestR2:
    def test_perfect(self):
        assert compute_r2([1,2,3], [1,2,3]) == 1.0
    def test_positive(self):
        assert compute_r2(y_true, y_pred) > 0.99

class TestResidualPlots:
    def test_returns_figure(self):
        fig = plot_residuals(y_true, y_pred, "Test")
        assert fig is not None
    def test_saves_file(self, tmp_path):
        path = str(tmp_path / "test_residuals.png")
        plot_residuals(y_true, y_pred, "Test", save_path=path)
        assert os.path.exists(path)
