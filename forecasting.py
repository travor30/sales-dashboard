"""
forecasting.py
==============
Reusable ML forecasting functions for sales prediction.
Includes linear regression, moving average, and exponential smoothing.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


def linear_regression_forecast(revenue: list, periods: int = 3) -> dict:
    """
    Fit a linear regression model and forecast future revenue.

    Args:
        revenue: List of historical revenue values
        periods: Number of future periods to forecast

    Returns:
        Dict with forecast, slope, intercept, MAE, R², fitted values
    """
    X = np.arange(len(revenue)).reshape(-1, 1)
    y = np.array(revenue)

    model = LinearRegression()
    model.fit(X, y)

    y_fitted = model.predict(X)
    mae = mean_absolute_error(y, y_fitted)
    r2 = r2_score(y, y_fitted)

    future_X = np.arange(len(revenue), len(revenue) + periods).reshape(-1, 1)
    forecast = model.predict(future_X)

    return {
        "forecast": [max(0, round(f)) for f in forecast.tolist()],
        "slope": round(float(model.coef_[0]), 2),
        "intercept": round(float(model.intercept_), 2),
        "mae": round(mae, 2),
        "r2": round(r2, 4),
        "fitted": [round(v) for v in y_fitted.tolist()],
        "model": "Linear Regression",
    }


def polynomial_forecast(revenue: list, degree: int = 2, periods: int = 3) -> dict:
    """
    Fit a polynomial regression model for non-linear trends.

    Args:
        revenue: List of historical revenue values
        degree: Polynomial degree (2 = quadratic, 3 = cubic)
        periods: Number of future periods to forecast

    Returns:
        Dict with forecast, MAE, R², fitted values
    """
    X = np.arange(len(revenue)).reshape(-1, 1)
    y = np.array(revenue)

    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X, y)

    y_fitted = model.predict(X)
    mae = mean_absolute_error(y, y_fitted)
    r2 = r2_score(y, y_fitted)

    future_X = np.arange(len(revenue), len(revenue) + periods).reshape(-1, 1)
    forecast = model.predict(future_X)

    return {
        "forecast": [max(0, round(f)) for f in forecast.tolist()],
        "mae": round(mae, 2),
        "r2": round(r2, 4),
        "fitted": [round(v) for v in y_fitted.tolist()],
        "model": f"Polynomial Regression (degree {degree})",
    }


def moving_average_forecast(revenue: list, window: int = 3, periods: int = 3) -> dict:
    """
    Simple moving average forecast.

    Args:
        revenue: List of historical revenue values
        window: Number of periods to average
        periods: Number of future periods to forecast

    Returns:
        Dict with forecast values and window size
    """
    if window > len(revenue):
        window = len(revenue)

    ma = sum(revenue[-window:]) / window

    return {
        "forecast": [round(ma)] * periods,
        "window": window,
        "model": f"Moving Average ({window}-period)",
    }


def exponential_smoothing_forecast(revenue: list, alpha: float = 0.3, periods: int = 3) -> dict:
    """
    Exponential smoothing forecast — recent data weighted more heavily.

    Args:
        revenue: List of historical revenue values
        alpha: Smoothing factor (0 = ignore recent, 1 = only use last value)
        periods: Number of future periods to forecast

    Returns:
        Dict with forecast values and smoothed series
    """
    smoothed = [revenue[0]]
    for i in range(1, len(revenue)):
        s = alpha * revenue[i] + (1 - alpha) * smoothed[-1]
        smoothed.append(round(s))

    last = smoothed[-1]
    forecast = [round(last)] * periods

    return {
        "forecast": forecast,
        "smoothed": smoothed,
        "alpha": alpha,
        "model": f"Exponential Smoothing (α={alpha})",
    }


def growth_rates(revenue: list) -> list:
    """Calculate month-over-month growth percentages."""
    return [
        round((revenue[i] - revenue[i - 1]) / revenue[i - 1] * 100, 1)
        for i in range(1, len(revenue))
    ]


def summary_stats(revenue: list, months: list) -> dict:
    """Return summary statistics for a revenue series."""
    return {
        "total": sum(revenue),
        "average": round(sum(revenue) / len(revenue)),
        "max": max(revenue),
        "max_month": months[revenue.index(max(revenue))],
        "min": min(revenue),
        "min_month": months[revenue.index(min(revenue))],
        "overall_growth_pct": round((revenue[-1] - revenue[0]) / revenue[0] * 100, 1),
    }


if __name__ == "__main__":
    revenue = [42000, 38000, 45000, 51000, 48000, 55000,
               62000, 59000, 67000, 71000, 78000, 85000]
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    print("=== Sales Forecasting Demo ===\n")

    lr = linear_regression_forecast(revenue)
    print(f"Linear Regression:      {lr['forecast']}")
    print(f"  Slope: ${lr['slope']:,}/month | R²: {lr['r2']}\n")

    ma = moving_average_forecast(revenue, window=3)
    print(f"Moving Average (3m):    {ma['forecast']}\n")

    es = exponential_smoothing_forecast(revenue, alpha=0.3)
    print(f"Exponential Smoothing:  {es['forecast']}\n")

    stats = summary_stats(revenue, months)
    print(f"Total revenue:    ${stats['total']:,}")
    print(f"Best month:       {stats['max_month']} (${stats['max']:,})")
    print(f"Overall growth:   {stats['overall_growth_pct']}%")
