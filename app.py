
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from forecast_model import train_and_forecast, load_data, BLOOD_GROUPS


st.set_page_config(
    page_title="Aura Blood Inventory AI",
    page_icon="🩸",
    layout="wide"
)


st.title(" Aura - Blood Inventory AI")
st.subheader("Blood Bank Demand Forecasting Dashboard")

st.info(
    "This project uses synthetic demonstration data. "
    "Forecasts are intended for educational purposes and are not "
    "validated clinical or operational recommendations."
)


@st.cache_data
def get_daily_data():
    return load_data()


daily = get_daily_data()


st.sidebar.header("Forecast Settings")

selected_group = st.sidebar.selectbox(
    "Select Blood Group",
    BLOOD_GROUPS,
    index=BLOOD_GROUPS.index("O+")
)

forecast_days = st.sidebar.slider(
    "Forecast Days",
    min_value=3,
    max_value=7,
    value=7
)

safety_stock_percent = st.sidebar.slider(
    "Extra Safety Stock (%)",
    min_value=0,
    max_value=50,
    value=20
)


with st.spinner("Training model and generating forecast..."):
    model, test, predictions, mae, rmse, forecast = train_and_forecast(
        blood_type=selected_group,
        forecast_days=forecast_days
    )


group_history = (
    daily[daily["Blood_Type"] == selected_group]
    .sort_values("Date")
    .copy()
)


st.divider()
st.header("📊 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Selected Blood Group",
    selected_group
)

col2.metric(
    "MAE",
    f"{mae:.2f} units"
)

col3.metric(
    "RMSE",
    f"{rmse:.2f} units"
)


st.caption(
    "MAE and RMSE measure prediction errors on the chronological "
    "test portion of the synthetic dataset. They are not accuracy percentages."
)


st.divider()
st.header("📈 Historical Blood Demand")

st.write(
    f"Daily issued units for blood group {selected_group}."
)

history_chart = (
    group_history.tail(90)
    .set_index("Date")["Units_Issued"]
)

st.line_chart(
    history_chart,
    x_label="Date",
    y_label="Units Issued",
    width="stretch"
)


st.divider()
st.header("🤖 Actual vs Predicted Demand")

comparison = pd.DataFrame({
    "Actual Demand": test["Units_Issued"].to_numpy(),
    "Predicted Demand": predictions
}, index=test["Date"])

st.line_chart(
    comparison,
    x_label="Date",
    y_label="Units Issued",
    width="stretch"
)


st.caption(
    "The comparison uses a chronological holdout test set. "
    "The predictions are estimates, not guaranteed demand values."
)


st.divider()
st.header(f"🔮 Next {forecast_days} Days Demand Forecast")

st.dataframe(
    forecast,
    use_container_width=False,
    width="stretch",
    hide_index=True
)


st.line_chart(
    forecast.set_index("Date")["Predicted_Demand"],
    x_label="Forecast Date",
    y_label="Predicted Units",
    width="stretch"
)


csv_data = forecast.to_csv(index=False).encode("utf-8")

safe_group_name = (
    selected_group
    .replace("+", "pos")
    .replace("-", "neg")
)

st.download_button(
    label="📥 Download Forecast CSV",
    data=csv_data,
    file_name=f"aura_{safe_group_name}_forecast.csv",
    mime="text/csv",
    width="stretch"
)


st.divider()
st.header("📦 Inventory Planning")

st.write(
    "Estimate a planning target using predicted demand and "
    "your selected safety-stock percentage."
)


total_demand = float(forecast["Predicted_Demand"].sum())

recommended_stock = round(
    total_demand * (1 + safety_stock_percent / 100)
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Forecast Demand",
    f"{total_demand:.2f} units"
)

col2.metric(
    "Extra Safety Stock",
    f"{safety_stock_percent}%"
)

col3.metric(
    "Suggested Stock Target",
    f"{recommended_stock} units"
)


st.caption(
    "This is a simplified demonstration estimate. It does not consider "
    "current inventory, expiry dates, actual collection capacity, "
    "blood compatibility, or hospital-specific requirements. "
    "It must not be used as a real-world clinical inventory recommendation."
)


st.divider()
st.header("ℹ️ About Aura")

st.markdown(
    """
    **Objective:** Forecast future demand for different blood groups.

    **Machine Learning Algorithm:** Random Forest Regressor.

    **Data Processing:** Pandas and NumPy.

    **Model Evaluation:** Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

    **Dashboard:** Streamlit.

    **Data Limitation:** The current dataset is synthetic and intended for demonstration.
    """
)


st.success("Dashboard loaded successfully!")

