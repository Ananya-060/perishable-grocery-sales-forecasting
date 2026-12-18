from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model_bundle.joblib"


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_catalogs():
    items = pd.read_csv(PROJECT_DIR / "items.csv")
    stores = pd.read_csv(PROJECT_DIR / "stores.csv")
    perishable_items = items.loc[items["perishable"] == 1]
    return perishable_items, stores


def parse_recent_sales(raw_sales):
    try:
        sales = [float(value.strip()) for value in raw_sales.split(",")]
    except ValueError as error:
        raise ValueError("Use comma-separated numbers only.") from error

    if len(sales) < 14:
        raise ValueError("Enter at least 14 recent sales values.")
    if any(value < 0 for value in sales):
        raise ValueError("Sales values cannot be negative.")
    return np.asarray(sales[-14:], dtype=float)


def build_feature_row(
    selected_date,
    store_nbr,
    item_nbr,
    onpromotion,
    recent_sales,
):
    lag_1 = recent_sales[-1]
    lag_7 = recent_sales[-7]
    lag_14 = recent_sales[-14]
    rolling_7 = recent_sales[-7:].mean()
    rolling_14 = recent_sales.mean()

    return pd.DataFrame(
        [
            {
                "store_nbr": store_nbr,
                "item_nbr": item_nbr,
                "onpromotion": int(onpromotion),
                "year": selected_date.year,
                "month": selected_date.month,
                "day_of_month": selected_date.day,
                "day_of_week": selected_date.weekday(),
                "week_of_year": selected_date.isocalendar().week,
                "is_weekend": int(selected_date.weekday() >= 5),
                "lag_1": lag_1,
                "lag_7": lag_7,
                "lag_14": lag_14,
                "rolling_7": rolling_7,
                "rolling_14": rolling_14,
            }
        ]
    )


st.set_page_config(
    page_title="Perishable Grocery Sales Forecasting",
    page_icon="🛒",
    layout="centered",
)

st.title("Perishable Grocery Sales Forecasting")
st.caption("LightGBM point forecast with MAPIE 92%-target conformal interval")

bundle = load_model_bundle()
items, stores = load_catalogs()

with st.sidebar:
    st.header("Forecast inputs")
    selected_date = st.date_input("Forecast date")
    store_nbr = st.selectbox(
        "Store",
        sorted(stores["store_nbr"].unique()),
    )
    item_nbr = st.selectbox(
        "Perishable item",
        sorted(items["item_nbr"].unique()),
    )
    onpromotion = st.checkbox("On promotion")

st.subheader("Recent sales history")
st.write("Enter the latest 14 daily sales values from oldest to newest.")
raw_sales = st.text_area(
    "Recent sales",
    value="5, 4, 6, 3, 7, 8, 5, 9, 6, 10, 7, 8, 9, 11",
    height=90,
)

if st.button("Generate forecast", type="primary"):
    try:
        recent_sales = parse_recent_sales(raw_sales)
        feature_row = build_feature_row(
            selected_date,
            store_nbr,
            item_nbr,
            onpromotion,
            recent_sales,
        )
        feature_row = feature_row[bundle["feature_columns"]]

        y_pred_log, interval_log = bundle["mapie"].predict_interval(feature_row)
        prediction = max(float(np.expm1(y_pred_log[0])), 0)
        lower = max(float(np.expm1(interval_log[0, 0, 0])), 0)
        upper = max(float(np.expm1(interval_log[0, 1, 0])), 0)

        st.subheader("Forecast")
        st.metric("Predicted sales", f"{prediction:.2f}")
        st.metric(
            "Conformal interval",
            f"{lower:.2f} – {upper:.2f}",
        )
        st.caption(
            "The interval is calibrated on a held-out period with a "
            "92% target coverage."
        )
    except ValueError as error:
        st.error(str(error))

with st.expander("Model information"):
    metrics = bundle["metrics"]
    st.write(
        {
            "RMSE": round(metrics["rmse"], 4),
            "MAE": round(metrics["mae"], 4),
            "Coverage": f"{metrics['coverage'] * 100:.2f}%",
            "Average interval width": round(
                metrics["average_interval_width"],
                4,
            ),
        }
    )
