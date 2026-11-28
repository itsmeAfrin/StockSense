
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch

try:
    from .lstm_model import DemandLSTM
except ImportError:
    from lstm_model import DemandLSTM


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/raw/train.csv"

RF_PATH = (
    ROOT / "data/processed/random_forest_model.pkl"
)

LSTM_PATH = (
    ROOT / "data/processed/lstm_model.pt"
)


# Original Random Forest features
FEATURES = [
    "store",
    "item",
    "year",
    "month",
    "day",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]


# Load dataset only once
@lru_cache(maxsize=1)
def load_data():

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        ["store", "item", "date"]
    )

    return df


# Load Random Forest only once
@lru_cache(maxsize=1)
def load_rf_model():

    model = joblib.load(RF_PATH)

    if list(model.feature_names_in_) != FEATURES:
        raise ValueError(
            "Random Forest feature mismatch."
        )

    return model


# Load LSTM only once
@lru_cache(maxsize=1)
def load_lstm_model():

    checkpoint = torch.load(
        LSTM_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = DemandLSTM()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


# Retrieve store and item history
def get_history(store, item):

    df = load_data()

    history = df.loc[
        (df["store"] == store)
        & (df["item"] == item),
        ["date", "sales"]
    ].copy()

    history = history.sort_values("date")

    if history.empty:
        raise ValueError(
            "Invalid store or item selection."
        )

    if len(history) < 28:
        raise ValueError(
            "At least 28 days of history required."
        )

    gaps = history["date"].diff().dropna()

    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "Sales history contains missing dates."
        )

    sales = history["sales"].to_numpy(
        dtype=float
    )

    if not np.isfinite(sales).all() or (sales < 0).any():
        raise ValueError("Invalid historical sales.")

    return history


# Generate Random Forest input features
def create_features(store, item, date, sales):

    row = {
        "store": store,
        "item": item,
        "year": date.year,
        "month": date.month,
        "day": date.day,
        "day_of_week": date.day_of_week,
        "is_weekend": int(date.day_of_week >= 5),
        "lag_1": sales[-1],
        "lag_7": sales[-7],
        "lag_14": sales[-14],
        "lag_28": sales[-28],
        "rolling_mean_7": np.mean(sales[-7:]),
        "rolling_mean_28": np.mean(sales[-28:])
    }

    return pd.DataFrame(
        [row],
        columns=FEATURES
    )


# Random Forest next-day prediction
def predict_rf(store, item, date, sales):

    model = load_rf_model()

    features = create_features(
        store, item, date, sales
    )

    prediction = model.predict(features)[0]

    return max(float(prediction), 0.0)


# LSTM next-day prediction
def predict_lstm(sales):

    model, checkpoint = load_lstm_model()

    sequence_length = checkpoint[
        "sequence_length"
    ]

    mean = checkpoint["mean"]
    std = checkpoint["std"]

    sequence = np.array(
        sales[-sequence_length:],
        dtype=np.float32
    )

    normalized = (sequence - mean) / std

    tensor = torch.tensor(
        normalized,
        dtype=torch.float32
    ).reshape(1, sequence_length, 1)

    with torch.no_grad():

        prediction = model(tensor).item()

    prediction = prediction * std + mean

    return max(float(prediction), 0.0)


# Main forecasting function
def forecast_demand(
    store,
    item,
    horizon=7,
    model_name="Random Forest"
):

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or not 1 <= horizon <= 90
    ):
        raise ValueError(
            "Forecast horizon must be an integer "
            "between 1 and 90 days."
        )

    if model_name not in [
        "Random Forest",
        "LSTM"
    ]:
        raise ValueError(
            "Unsupported forecasting model."
        )

    history = get_history(store, item)

    sales = history["sales"].astype(
        float
    ).tolist()

    last_date = history["date"].iloc[-1]

    forecasts = []

    for day in range(1, horizon + 1):

        forecast_date = (
            last_date + pd.Timedelta(days=day)
        )

        if model_name == "Random Forest":

            prediction = predict_rf(
                store,
                item,
                forecast_date,
                sales
            )

        else:

            prediction = predict_lstm(sales)

        if not np.isfinite(prediction):
            raise ValueError(
                "Model returned an invalid prediction."
            )

        # Use prediction for subsequent future days
        sales.append(prediction)

        forecasts.append({
            "date": forecast_date.strftime(
                "%Y-%m-%d"
            ),
            "predicted_demand": round(
                prediction, 2
            )
        })

    forecast_df = pd.DataFrame(forecasts)

    return forecast_df


# Test both forecasting models
if __name__ == "__main__":

    for model_name in [
        "Random Forest",
        "LSTM"
    ]:

        print("\n" + "=" * 45)
        print("Model:", model_name)
        print("=" * 45)

        result = forecast_demand(
            store=1,
            item=1,
            horizon=7,
            model_name=model_name
        )

        print(result.to_string(index=False))

        print(
            "\nTotal forecast demand:",
            round(
                result["predicted_demand"].sum(),
                2
            )
        )

        print(
            "Average daily demand:",
            round(
                result["predicted_demand"].mean(),
                2
            )
        )

    print("\nPrediction engine test completed!")
