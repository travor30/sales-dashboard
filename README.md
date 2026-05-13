# 📈 Sales Dashboard with Predictions

An interactive sales analytics dashboard with **ML-powered revenue forecasting**. Upload your own CSV or explore built-in sample datasets. Built with Python, Streamlit, and scikit-learn.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)
![Tests](https://img.shields.io/badge/Tests-pytest-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📸 Features

- **3 forecasting models** — Linear Regression, Moving Average, Exponential Smoothing
- **Interactive charts** — revenue trends, product breakdown, regional performance, growth rates
- **Upload your own data** — drop in any CSV with a revenue column
- **Model evaluation** — MAE and R² scores shown for each forecast
- **CSV export** — download processed data with forecasts included
- **Sidebar controls** — adjust forecast window, model parameters in real time

---

## 🚀 Getting Started

```bash
git clone https://github.com/YOUR_USERNAME/sales-dashboard.git
cd sales-dashboard
pip install -r requirements.txt
streamlit run app.py
```

---

## 🧪 Running Tests

```bash
python -m pytest tests.py -v
```

---

## 🤖 How the ML Works

### Linear Regression
Fits a straight line through historical data using least squares. Best for steady growth trends.

```
Revenue = slope × month + intercept
```

### Moving Average
Averages the last N months. Simple but effective for stable, cyclical data.

```
Forecast = mean(last N months)
```

### Exponential Smoothing
Weights recent data more heavily than older data. Good for data with recent trend shifts.

```
S(t) = α × Revenue(t) + (1 - α) × S(t-1)
```

### Model Evaluation
- **R²** — how well the model fits (1.0 = perfect, 0 = no fit)
- **MAE** — average dollar error in the fitted values

---

## 📁 Project Structure

```
sales-dashboard/
├── app.py              # Streamlit web application
├── forecasting.py      # ML forecasting module (reusable)
├── tests.py            # Unit tests (pytest)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Streamlit | Web UI |
| Plotly | Interactive charts |
| pandas | Data processing |
| NumPy | Numerical computing |
| scikit-learn | ML models (LinearRegression, PolynomialFeatures) |
| pytest | Unit testing |

---

## 📊 Sample Datasets

Three built-in datasets to explore:

| Dataset | Description |
|---------|-------------|
| Retail Store | Brick-and-mortar shop with seasonal patterns |
| SaaS Company | Steady MRR growth typical of subscription businesses |
| E-commerce | High-volume with strong Q4 seasonality |

---

## 🔮 Future Improvements

- [ ] ARIMA / SARIMA time series models
- [ ] Seasonality detection and decomposition
- [ ] Anomaly detection (flag unusual months)
- [ ] Multi-product forecasting
- [ ] Confidence intervals on forecasts
- [ ] Connect to Google Sheets or SQL database

---

## 📄 License

MIT — free to use, modify, and distribute.

---

## 🙋 About

Built as a portfolio project demonstrating data science, machine learning, interactive visualisation, and software engineering skills.
