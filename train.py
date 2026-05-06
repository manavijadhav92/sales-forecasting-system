
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

import pandas as pd
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from prophet import Prophet
# =========================
# LOAD DATASET
# =========================

df = pd.read_excel("data/Forecasting Case- Study.xlsx")

print("\nDATASET LOADED SUCCESSFULLY\n")

# =========================
# DATE CONVERSION
# =========================

df['Date'] = pd.to_datetime(df['Date'])

# Sort by date
df = df.sort_values('Date')

# =========================
# RENAME COLUMNS
# =========================

df = df.rename(columns={
    'Date': 'date',
    'Total': 'sales',
    'State': 'state'
})

# =========================
# FILTER CATEGORY
# =========================

df = df[df['Category'] == 'Beverages']

# =========================
# FILTER STATE
# =========================

df = df[df['state'] == 'California']

print("\nFILTERED DATA\n")
print(df.head())

# =========================
# SET DATE AS INDEX
# =========================

df = df.set_index('date')

# =========================
# HANDLE MISSING DATES
# =========================

df = df.asfreq('D')

# =========================
# HANDLE MISSING VALUES
# =========================

df['sales'] = df['sales'].interpolate()

# =========================
# FEATURE ENGINEERING
# =========================

# Lag Features
df['lag_1'] = df['sales'].shift(1)
df['lag_7'] = df['sales'].shift(7)
df['lag_30'] = df['sales'].shift(30)

# Rolling Features
df['rolling_mean_7'] = df['sales'].rolling(7).mean()
df['rolling_std_7'] = df['sales'].rolling(7).std()

# Date Features
df['month'] = df.index.month
df['dayofweek'] = df.index.dayofweek

# Remove Null Values
df = df.dropna()

print("\nFEATURE ENGINEERING COMPLETED\n")

print(df.head())

print("\nCOLUMNS:\n")
print(df.columns)

# =========================
# TRAIN TEST SPLIT
# =========================

train_size = int(len(df) * 0.8)

train = df[:train_size]
test = df[train_size:]

print("\nTRAIN SIZE:", len(train))
print("TEST SIZE:", len(test))

# =========================
# TRAIN ARIMA MODEL
# =========================

print("\nTRAINING ARIMA MODEL...\n")

arima_model = ARIMA(
    train['sales'],
    order=(5, 1, 0)
)

arima_fit = arima_model.fit()

print("\nARIMA TRAINING COMPLETED\n")

# =========================
# FORECAST
# =========================

arima_predictions = arima_fit.forecast(
    steps=len(test)
)

print("\nPREDICTIONS:\n")
print(arima_predictions)

# =========================
# EVALUATION
# =========================

arima_mae = mean_absolute_error(
    test['sales'],
    arima_predictions
)

arima_rmse = mean_squared_error(
    test['sales'],
    arima_predictions
) ** 0.5

print("\nMODEL PERFORMANCE\n")

print("ARIMA MAE :", arima_mae)
print("ARIMA RMSE:", arima_rmse)



# =========================
# PROPHET MODEL
# =========================

print("\nTRAINING PROPHET MODEL...\n")

# Prepare dataframe for Prophet
prophet_df = df.reset_index()[['date', 'sales']]

prophet_df.columns = ['ds', 'y']

# Train/test split
prophet_train = prophet_df[:train_size]
prophet_test = prophet_df[train_size:]

# Initialize Prophet
prophet_model = Prophet()

# Train model
prophet_model.fit(prophet_train)

# Create future dataframe
future = prophet_model.make_future_dataframe(
    periods=len(prophet_test)
)

# Forecast
forecast = prophet_model.predict(future)

# Get predictions
prophet_predictions = forecast['yhat'][-len(prophet_test):].values

print("\nPROPHET TRAINING COMPLETED\n")

# =========================
# PROPHET EVALUATION
# =========================

prophet_mae = mean_absolute_error(
    prophet_test['y'],
    prophet_predictions
)

prophet_rmse = mean_squared_error(
    prophet_test['y'],
    prophet_predictions
) ** 0.5

print("\nPROPHET PERFORMANCE\n")

print("PROPHET MAE :", prophet_mae)
print("PROPHET RMSE:", prophet_rmse)


# =========================
# XGBOOST MODEL
# =========================

print("\nTRAINING XGBOOST MODEL...\n")

# Feature columns
features = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'month',
    'dayofweek'
]

# Prepare training data
X_train = train[features]
y_train = train['sales']

# Prepare testing data
X_test = test[features]
y_test = test['sales']

# Initialize model
xgb_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5
)

# Train model
xgb_model.fit(X_train, y_train)

# Predictions
xgb_predictions = xgb_model.predict(X_test)

print("\nXGBOOST TRAINING COMPLETED\n")

# =========================
# XGBOOST EVALUATION
# =========================

xgb_mae = mean_absolute_error(
    y_test,
    xgb_predictions
)

xgb_rmse = mean_squared_error(
    y_test,
    xgb_predictions
) ** 0.5

print("\nXGBOOST PERFORMANCE\n")

print("XGBOOST MAE :", xgb_mae)
print("XGBOOST RMSE:", xgb_rmse)


# =========================
# LSTM MODEL
# =========================

print("\nTRAINING LSTM MODEL...\n")

# Scale data
scaler = MinMaxScaler()

scaled_sales = scaler.fit_transform(
    df[['sales']]
)

# Create sequences
X = []
y = []

sequence_length = 7

for i in range(sequence_length, len(scaled_sales)):

    X.append(
        scaled_sales[i-sequence_length:i]
    )

    y.append(
        scaled_sales[i]
    )

X = np.array(X)
y = np.array(y)

# Train/test split
split = int(len(X) * 0.8)

X_train_lstm = X[:split]
X_test_lstm = X[split:]

y_train_lstm = y[:split]
y_test_lstm = y[split:]

# Build model
lstm_model = Sequential()

lstm_model.add(
    LSTM(
        50,
        activation='relu',
        input_shape=(X_train_lstm.shape[1], 1)
    )
)

lstm_model.add(Dense(1))

# Compile model
lstm_model.compile(
    optimizer='adam',
    loss='mse'
)

# Train
lstm_model.fit(
    X_train_lstm,
    y_train_lstm,
    epochs=20,
    batch_size=16,
    verbose=1
)

# Predictions
lstm_predictions = lstm_model.predict(
    X_test_lstm
)

# Inverse transform
lstm_predictions = scaler.inverse_transform(
    lstm_predictions
)

y_test_actual = scaler.inverse_transform(
    y_test_lstm
)

print("\nLSTM TRAINING COMPLETED\n")

# =========================
# LSTM EVALUATION
# =========================

lstm_mae = mean_absolute_error(
    y_test_actual,
    lstm_predictions
)

lstm_rmse = mean_squared_error(
    y_test_actual,
    lstm_predictions
) ** 0.5

print("\nLSTM PERFORMANCE\n")

print("LSTM MAE :", lstm_mae)
print("LSTM RMSE:", lstm_rmse)

# =========================
# BEST MODEL SELECTION
# =========================

results = {
    "ARIMA": arima_rmse,
    "Prophet": prophet_rmse,
    "XGBoost": xgb_rmse,
    "LSTM": lstm_rmse
}

best_model = min(results, key=results.get)

print("\nMODEL COMPARISON\n")

for model, score in results.items():
    print(f"{model} RMSE: {score}")

print("\nBEST MODEL:", best_model)
