
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = Path(__file__).resolve().parent / "data"

BLOOD_GROUPS = ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"]

FEATURES = [
    "day_of_week",
    "month",
    "day_of_month",
    "day_of_year",
    "lag_1",
    "lag_7",
    "rolling_mean_7"
]


def load_data():
    issuance = pd.read_csv(DATA_DIR / "issuance_log.csv")
    issuance["Date"] = pd.to_datetime(issuance["Date"])

    daily = (
        issuance.groupby(["Date", "Blood_Type"])["Units_Issued"]
        .sum()
        .reset_index()
    )

    all_dates = pd.date_range(
        start=daily["Date"].min(),
        end=daily["Date"].max(),
        freq="D"
    )

    blood_groups = sorted(
        set(BLOOD_GROUPS) | set(daily["Blood_Type"].unique())
    )

    full_index = pd.MultiIndex.from_product(
        [all_dates, blood_groups],
        names=["Date", "Blood_Type"]
    )

    daily = (
        daily.set_index(["Date", "Blood_Type"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    daily["Units_Issued"] = daily["Units_Issued"].astype(int)

    return daily


def create_features(df):
    df = df.sort_values("Date").copy()

    df["day_of_week"] = df["Date"].dt.day_of_week
    df["month"] = df["Date"].dt.month
    df["day_of_month"] = df["Date"].dt.day
    df["day_of_year"] = df["Date"].dt.day_of_year

    df["lag_1"] = df["Units_Issued"].shift(1)
    df["lag_7"] = df["Units_Issued"].shift(7)

    df["rolling_mean_7"] = (
        df["Units_Issued"].shift(1).rolling(window=7).mean()
    )

    return df


def train_and_forecast(blood_type="O+", forecast_days=7):
    if blood_type not in BLOOD_GROUPS:
        raise ValueError(f"Unsupported blood group: {blood_type}")

    if not 1 <= forecast_days <= 30:
        raise ValueError("forecast_days must be between 1 and 30")

    daily = load_data()

    history = (
        daily[daily["Blood_Type"] == blood_type]
        .sort_values("Date")
        .copy()
        .reset_index(drop=True)
    )

    data = create_features(history).dropna().reset_index(drop=True)

    if len(data) < 30:
        raise ValueError("Not enough historical data to train the model.")

    split = int(len(data) * 0.8)

    train = data.iloc[:split]
    test = data.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    )

    model.fit(train[FEATURES], train["Units_Issued"])

    predictions = model.predict(test[FEATURES])
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(
        test["Units_Issued"],
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            test["Units_Issued"],
            predictions
        )
    )

    # Retrain using all available historical data
    model.fit(data[FEATURES], data["Units_Issued"])

    dates = list(history["Date"])
    values = list(history["Units_Issued"])

    future_results = []

    for _ in range(forecast_days):
        next_date = dates[-1] + pd.Timedelta(days=1)

        row = pd.DataFrame([{
            "day_of_week": next_date.day_of_week,
            "month": next_date.month,
            "day_of_month": next_date.day,
            "day_of_year": next_date.day_of_year,
            "lag_1": values[-1],
            "lag_7": values[-7],
            "rolling_mean_7": np.mean(values[-7:])
        }])

        predicted_demand = float(
            model.predict(row[FEATURES])[0]
        )

        predicted_demand = round(max(0, predicted_demand), 2)

        future_results.append({
            "Date": next_date.strftime("%Y-%m-%d"),
            "Blood_Type": blood_type,
            "Predicted_Demand": predicted_demand
        })

        dates.append(next_date)
        values.append(predicted_demand)

    forecast_df = pd.DataFrame(future_results)

    return model, test, predictions, mae, rmse, forecast_df


if __name__ == "__main__":
    print("Training blood demand forecasting model...")

    for blood_type in BLOOD_GROUPS:
        model, test, predictions, mae, rmse, forecast = (
            train_and_forecast(
                blood_type=blood_type,
                forecast_days=7
            )
        )

        print(f"\nBlood Group: {blood_type}")
        print(f"MAE: {mae:.2f} units")
        print(f"RMSE: {rmse:.2f} units")
        print(forecast.to_string(index=False))

    print("\nForecasting completed.")

