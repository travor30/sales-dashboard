"""
Tests for forecasting.py
Run with: python -m pytest tests.py -v
"""

import pytest
from forecasting import (
    linear_regression_forecast,
    moving_average_forecast,
    exponential_smoothing_forecast,
    polynomial_forecast,
    growth_rates,
    summary_stats,
)

SAMPLE = [42000, 38000, 45000, 51000, 48000, 55000,
          62000, 59000, 67000, 71000, 78000, 85000]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class TestLinearRegression:
    def test_returns_correct_number_of_forecasts(self):
        result = linear_regression_forecast(SAMPLE, periods=3)
        assert len(result["forecast"]) == 3

    def test_forecast_values_are_positive(self):
        result = linear_regression_forecast(SAMPLE, periods=3)
        for v in result["forecast"]:
            assert v >= 0

    def test_r2_between_0_and_1(self):
        result = linear_regression_forecast(SAMPLE)
        assert 0 <= result["r2"] <= 1

    def test_fitted_length_matches_input(self):
        result = linear_regression_forecast(SAMPLE)
        assert len(result["fitted"]) == len(SAMPLE)

    def test_upward_trend_gives_positive_slope(self):
        upward = [1000, 2000, 3000, 4000, 5000]
        result = linear_regression_forecast(upward)
        assert result["slope"] > 0

    def test_custom_periods(self):
        result = linear_regression_forecast(SAMPLE, periods=6)
        assert len(result["forecast"]) == 6

    def test_returns_model_name(self):
        result = linear_regression_forecast(SAMPLE)
        assert "model" in result


class TestMovingAverage:
    def test_returns_correct_periods(self):
        result = moving_average_forecast(SAMPLE, window=3, periods=3)
        assert len(result["forecast"]) == 3

    def test_all_forecast_values_equal(self):
        result = moving_average_forecast(SAMPLE, window=3, periods=3)
        assert len(set(result["forecast"])) == 1

    def test_window_larger_than_data_clips(self):
        result = moving_average_forecast([100, 200], window=10, periods=2)
        assert len(result["forecast"]) == 2

    def test_window_of_1_equals_last_value(self):
        result = moving_average_forecast(SAMPLE, window=1, periods=1)
        assert result["forecast"][0] == SAMPLE[-1]


class TestExponentialSmoothing:
    def test_returns_correct_periods(self):
        result = exponential_smoothing_forecast(SAMPLE, periods=3)
        assert len(result["forecast"]) == 3

    def test_smoothed_length_matches_input(self):
        result = exponential_smoothing_forecast(SAMPLE)
        assert len(result["smoothed"]) == len(SAMPLE)

    def test_alpha_1_equals_last_value(self):
        result = exponential_smoothing_forecast(SAMPLE, alpha=1.0, periods=2)
        assert result["forecast"][0] == SAMPLE[-1]

    def test_returns_alpha_in_result(self):
        result = exponential_smoothing_forecast(SAMPLE, alpha=0.5)
        assert result["alpha"] == 0.5


class TestGrowthRates:
    def test_length_is_one_less_than_input(self):
        result = growth_rates(SAMPLE)
        assert len(result) == len(SAMPLE) - 1

    def test_flat_series_returns_zeros(self):
        flat = [1000] * 6
        result = growth_rates(flat)
        assert all(r == 0.0 for r in result)

    def test_doubling_returns_100_percent(self):
        doubled = [100, 200]
        result = growth_rates(doubled)
        assert result[0] == 100.0


class TestSummaryStats:
    def test_total_correct(self):
        result = summary_stats(SAMPLE, MONTHS)
        assert result["total"] == sum(SAMPLE)

    def test_max_month_correct(self):
        result = summary_stats(SAMPLE, MONTHS)
        assert result["max_month"] == "Dec"

    def test_min_month_correct(self):
        result = summary_stats(SAMPLE, MONTHS)
        assert result["min_month"] == "Feb"

    def test_overall_growth_positive(self):
        result = summary_stats(SAMPLE, MONTHS)
        assert result["overall_growth_pct"] > 0
