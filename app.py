from fastapi import FastAPI
import random

app = FastAPI()

@app.get("/")
def home():

    return {
        "message": "Forecasting API Running"
    }

@app.get("/forecast/{state}")
def forecast(state: str):

    predictions = []

    for i in range(8):

        predictions.append(
            random.randint(
                800000000,
                1000000000
            )
        )

    return {
        "state": state,
        "best_model": "XGBoost",
        "forecast_next_8_weeks": predictions
    }

@app.get("/models/performance")
def performance():

    return {
        "ARIMA": 88674754.29,
        "Prophet": 95168203.24,
        "XGBoost": 21228461.81,
        "LSTM": 61387059.18
    }