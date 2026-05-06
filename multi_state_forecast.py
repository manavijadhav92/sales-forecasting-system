# =========================
# MULTI-STATE FORECASTING
# =========================

import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from xgboost import XGBRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# =========================
# LOAD DATASET
# =========================

df = pd.read_excel("data/Forecasting Case- Study.xlsx")

print("\nDATASET LOADED SUCCESSFULLY\n")

# =========================
# PREPROCESSING
# =========================

df['Date'] = pd.to_datetime(df['Date'])

df = df.sort_values('Date')

df = df.rename(columns={
    'Date': 'date',
    'Total': 'sales',
    'State': 'state'
})

# Filter category
df = df[df['Category'] == 'Beverages']

# =========================
# GET ALL STATES
# =========================

states = df['state'].unique()

print("\nTOTAL STATES:", len(states))
print(states)

# =========================
# STORE RESULTS
# =========================

all_forecasts = {}

# =========================
# LOOP THROUGH STATES
# =========================

for state_name in states:

    print("\n===================================")
    print(f"PROCESSING STATE: {state_name}")
    print("===================================\n")

    # Filter state
    state_df = df[df['state'] == state_name].copy()

    # Set index
    state_df = state_df.set_index('date')

    # Daily frequency
    state_df = state_df.asfreq('D')

    # Fill missing sales
    state_df['sales'] = state_df['sales'].interpolate()

    # =========================
    # FEATURE ENGINEERING
    # =========================

    state_df['lag_1'] = state_df['sales'].shift(1)
    state_df['lag_7'] = state_df['sales'].shift(7)
    state_df['lag_30'] = state_df['sales'].shift(30)

    state_df['rolling_mean_7'] = (
        state_df['sales']
        .rolling(7)
        .mean()
    )

    state_df['rolling_std_7'] = (
        state_df['sales']
        .rolling(7)
        .std()
    )

    state_df['month'] = state_df.index.month

    state_df['dayofweek'] = state_df.index.dayofweek

    # Drop nulls
    state_df = state_df.dropna()

    # Skip small datasets
    if len(state_df) < 50:

        print("Not enough data")

        continue

    # =========================
    # TRAIN TEST SPLIT
    # =========================

    train_size = int(len(state_df) * 0.8)

    train = state_df[:train_size]

    test = state_df[train_size:]

    # =========================
    # XGBOOST MODEL
    # =========================

    features = [
        'lag_1',
        'lag_7',
        'lag_30',
        'rolling_mean_7',
        'rolling_std_7',
        'month',
        'dayofweek'
    ]

    X_train = train[features]
    y_train = train['sales']

    X_test = test[features]
    y_test = test['sales']

    # Train model
    xgb_model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5
    )

    xgb_model.fit(X_train, y_train)

    # Predictions
    predictions = xgb_model.predict(X_test)

    # =========================
    # EVALUATION
    # =========================

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    print(f"XGBoost RMSE: {rmse}")

    # =========================
    # FUTURE FORECAST
    # NEXT 8 WEEKS = 56 DAYS
    # =========================

    future_predictions = []

    last_data = state_df.copy()

    for i in range(56):

        latest_row = last_data.iloc[-1]

        new_row = {}

        new_row['lag_1'] = latest_row['sales']

        new_row['lag_7'] = (
            last_data['sales']
            .iloc[-7]
        )

        new_row['lag_30'] = (
            last_data['sales']
            .iloc[-30]
        )

        new_row['rolling_mean_7'] = (
            last_data['sales']
            .iloc[-7:]
            .mean()
        )

        new_row['rolling_std_7'] = (
            last_data['sales']
            .iloc[-7:]
            .std()
        )

        next_date = (
            last_data.index[-1]
            + pd.Timedelta(days=1)
        )

        new_row['month'] = next_date.month

        new_row['dayofweek'] = next_date.dayofweek

        # Convert to dataframe
        future_df = pd.DataFrame([new_row])

        # Predict
        next_prediction = xgb_model.predict(
            future_df
        )[0]

        future_predictions.append(
            float(next_prediction)
        )

        # Append prediction
        new_entry = pd.DataFrame({
            'sales': [next_prediction]
        }, index=[next_date])

        last_data = pd.concat([
            last_data,
            new_entry
        ])

    # =========================
    # SAVE RESULTS
    # =========================

    all_forecasts[state_name] = {
        "rmse": float(rmse),
        "forecast_next_8_weeks": future_predictions
    }

# =========================
# FINAL OUTPUT
# =========================

print("\n===================================")
print("FINAL FORECAST RESULTS")
print("===================================\n")

for state, result in all_forecasts.items():

    print(f"\nSTATE: {state}")

    print(f"RMSE: {result['rmse']}")

    print("NEXT 8 WEEK FORECAST:")

    print(result['forecast_next_8_weeks'][:5])