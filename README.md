# End-to-End Time Series Forecasting System with REST API

## Project Overview

This project is a production-ready time series forecasting system developed for multi-state sales prediction.

The system:
- Trains multiple forecasting models
- Compares model performance
- Automatically selects the best model
- Forecasts next 8 weeks of sales
- Exposes predictions through REST APIs using FastAPI

---

# Objective

Forecast next 8 weeks of sales for each state using historical sales data.

---

# Models Implemented

The following forecasting models were implemented and compared:

1. ARIMA
2. Facebook Prophet
3. XGBoost
4. LSTM (Deep Learning)

---

# Feature Engineering

Implemented advanced time-series feature engineering including:

- Lag Features
  - t-1
  - t-7
  - t-30

- Rolling Statistics
  - Rolling Mean
  - Rolling Standard Deviation

- Date Features
  - Month
  - Day of Week

- Missing value handling
- Missing date handling

Lag feature concept:

x(t-1), x(t-7), x(t-30)

---

# Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Statsmodels
- Prophet
- XGBoost
- TensorFlow / Keras
- FastAPI
- Uvicorn

---

# Project Structure

```text
forecasting-system/
│
├── data/
│   └── Forecasting Case- Study.xlsx
│
├── train.py
├── multi_state_forecast.py
├── app.py
├── requirements.txt
├── README.md
│
└── venv/