
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# Application configuration
st.set_page_config(
    page_title="StockSense",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

API_URL = os.getenv(
    "STOCKSENSE_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# Custom dashboard styling
st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #172235;
    border: 1px solid #293548;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
}

[data-testid="stSidebar"] {
    background-color: #111C2E;
}

.stButton > button {
    background-color: #0D9488;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    min-height: 45px;
}

.hero {
    background: linear-gradient(
        120deg, #172235, #164E63
    );
    padding: 32px;
    border-radius: 16px;
    border: 1px solid #334155;
    margin-bottom: 24px;
}

.hero h1 {
    color: #F8FAFC;
    margin: 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# Backend communication
def api_request(endpoint, payload=None):

    try:

        if payload is None:

            response = requests.get(
                f"{API_URL}{endpoint}",
                timeout=30
            )

        else:

            response = requests.post(
                f"{API_URL}{endpoint}",
                json=payload,
                timeout=120
            )

        if not response.ok:

            try:
                detail = response.json().get(
                    "detail",
                    response.text
                )
            except ValueError:
                detail = response.text

            st.error(
                f"API error {response.status_code}: "
                f"{detail}"
            )

            return None

        return response.json()

    except requests.exceptions.ConnectionError:

        st.error(
            "Backend is unavailable. "
            "Start the FastAPI server."
        )

    except requests.exceptions.Timeout:

        st.error(
            "The request timed out. "
            "Please try again."
        )

    except requests.exceptions.RequestException as error:

        st.error(f"Request failed: {error}")

    except ValueError:

        st.error("Invalid API response.")

    return None


@st.cache_data(ttl=300)
def get_metadata(api_url):

    response = requests.get(
        f"{api_url}/metadata",
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# Reusable forecast chart
def display_forecast(result):

    df = pd.DataFrame(result["forecast"])

    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    st.subheader("Daily Demand Forecast")

    st.line_chart(
        df.set_index("date")[
            "predicted_demand"
        ],
        color="#2DD4BF",
        height=320
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Forecast CSV",
        data=df.to_csv(index=False),
        file_name="stocksense_forecast.csv",
        mime="text/csv"
    )


# Sidebar navigation
with st.sidebar:

    st.title("📊 StockSense")

    st.caption(
        "Retail Intelligence Platform"
    )

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "🏠 Home",
            "📈 Demand Forecast",
            "📦 Inventory Planner",
            "📊 Insights & Analytics",
            "ℹ️ About"
        ]
    )

    st.divider()

    try:

        health = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        if health.ok:
            st.success("Backend Online")
        else:
            st.error("Backend Offline")

    except requests.exceptions.RequestException:

        st.error("Backend Offline")

    st.caption("StockSense v1.0")
    st.caption("Machine Learning + Deep Learning")


# HOME PAGE
if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>StockSense</h1>
        <p>
        Retail Demand Forecasting and Inventory
        Replenishment Planning using Machine Learning
        and Deep Learning
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Sales Records", "913,000")
    c2.metric("Retail Stores", "10")
    c3.metric("Products", "50")
    c4.metric("Best Model R²", "93.08%")

    st.caption(
        "Dataset and model metrics from the "
        "historical project evaluation."
    )

    st.subheader("Application Capabilities")

    left, right = st.columns(2)

    with left:

        st.info("""
        ### Demand Forecasting

        Generate future daily sales predictions
        using Random Forest or LSTM models.
        """)

        st.info("""
        ### Inventory Replenishment

        Calculate safety stock, reorder points
        and recommended purchase quantities.
        """)

    with right:

        st.info("""
        ### Machine Learning & Deep Learning

        Compare four evaluated forecasting models
        and select a supported prediction engine.
        """)

        st.info("""
        ### Business Decision Support

        Identify potential stock shortages
        and excess inventory using risk indicators.
        """)

    st.subheader("System Architecture")

    st.code(
        "User → Streamlit → FastAPI\n"
        "         ↓\n"
        "Forecasting Engine → ML / DL Models\n"
        "         ↓\n"
        "Inventory Engine → Recommendations",
        language="text"
    )

    st.warning(
        "Demonstration dataset: January 2013 "
        "to December 2017. Future forecasts "
        "begin after the last historical date."
    )


# DEMAND FORECAST PAGE
elif page == "📈 Demand Forecast":

    st.title("Demand Forecasting")

    st.caption(
        "Generate predictions using trained AI models."
    )

    try:
        metadata = get_metadata(API_URL)
    except (requests.exceptions.RequestException,
            ValueError):
        st.error("Unable to load dataset information.")
        st.stop()

    with st.form("forecast_form"):

        c1, c2 = st.columns(2)

        store = c1.selectbox(
            "Retail Store",
            metadata["stores"]
        )

        item = c2.selectbox(
            "Product ID",
            metadata["items"]
        )

        c3, c4 = st.columns(2)

        horizon = c3.slider(
            "Forecast Horizon (days)",
            min_value=1,
            max_value=90,
            value=7
        )

        model = c4.selectbox(
            "Forecasting Model",
            metadata["models"]
        )

        submitted = st.form_submit_button(
            "Generate Forecast",
            use_container_width=True
        )

    if submitted:

        st.session_state.pop(
            "forecast_result", None
        )

        payload = {
            "store": int(store),
            "item": int(item),
            "horizon": int(horizon),
            "model_name": model
        }

        with st.spinner("Generating forecast..."):

            result = api_request(
                "/forecast",
                payload
            )

        if result is not None:

            st.session_state[
                "forecast_result"
            ] = result

    result = st.session_state.get(
        "forecast_result"
    )

    if result:

        st.success("Forecast generated successfully.")

        st.caption(
            f"Store {result['store']} | "
            f"Item {result['item']} | "
            f"{result['model']} | "
            f"{result['horizon']} days"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Predicted Demand",
            f"{result['total_forecast_demand']:.2f}"
        )

        c2.metric(
            "Average Daily Demand",
            f"{result['average_daily_demand']:.2f}"
        )

        c3.metric(
            "Forecast Horizon",
            f"{result['horizon']} days"
        )

        display_forecast(result)

        st.caption(
            "Recursive multi-day forecasts are "
            "estimates, not guaranteed future sales."
        )


# INVENTORY PLANNER PAGE
elif page == "📦 Inventory Planner":

    st.title("Inventory Replenishment Planner")

    st.caption(
        "Convert demand forecasts into stock decisions."
    )

    try:
        metadata = get_metadata(API_URL)
    except (requests.exceptions.RequestException,
            ValueError):
        st.error("Unable to load dataset information.")
        st.stop()

    with st.form("inventory_form"):

        c1, c2, c3 = st.columns(3)

        store = c1.selectbox(
            "Retail Store",
            metadata["stores"]
        )

        item = c2.selectbox(
            "Product ID",
            metadata["items"]
        )

        model = c3.selectbox(
            "Forecasting Model",
            metadata["models"]
        )

        c4, c5 = st.columns(2)

        current_inventory = c4.number_input(
            "Current Inventory (units)",
            min_value=0,
            value=60,
            step=1
        )

        pending_orders = c5.number_input(
            "Pending Purchase Orders (units)",
            min_value=0,
            value=10,
            step=1
        )

        c6, c7, c8 = st.columns(3)

        lead_time = c6.number_input(
            "Supplier Lead Time (days)",
            min_value=1,
            max_value=90,
            value=7
        )

        horizon = c7.number_input(
            "Forecast Horizon (days)",
            min_value=1,
            max_value=90,
            value=7
        )

        service_level = c8.selectbox(
            "Target Service Level",
            [0.90, 0.95, 0.97, 0.99],
            index=1,
            format_func=lambda x: f"{x:.0%}"
        )

        submitted = st.form_submit_button(
            "Calculate Replenishment",
            use_container_width=True
        )

    if submitted:

        st.session_state.pop(
            "inventory_result", None
        )

        payload = {
            "store": int(store),
            "item": int(item),
            "model_name": model,
            "current_inventory": int(
                current_inventory
            ),
            "pending_orders": int(pending_orders),
            "lead_time": int(lead_time),
            "horizon": int(horizon),
            "service_level": float(service_level)
        }

        with st.spinner("Analyzing inventory..."):

            result = api_request(
                "/inventory",
                payload
            )

        if result is not None:

            st.session_state[
                "inventory_result"
            ] = result

    result = st.session_state.get(
        "inventory_result"
    )

    if result:

        st.caption(
            f"Store {result['store']} | "
            f"Item {result['item']} | "
            f"{result['model']}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Forecast Demand",
            result["total_forecast_demand"]
        )

        c2.metric(
            "Safety Stock",
            result["safety_stock"]
        )

        c3.metric(
            "Reorder Point",
            result["reorder_point"]
        )

        c4.metric(
            "Recommended Order",
            result["recommended_order"]
        )

        st.subheader("Inventory Position")

        inventory_df = pd.DataFrame({
            "Category": [
                "Current Stock",
                "Pending Orders",
                "Inventory Position",
                "Reorder Point"
            ],
            "Units": [
                result["current_inventory"],
                result["pending_orders"],
                result["inventory_position"],
                result["reorder_point"]
            ]
        })

        st.bar_chart(
            inventory_df.set_index("Category"),
            color="#14B8A6"
        )

        st.subheader("Risk Assessment")

        c1, c2 = st.columns(2)

        for column, label, risk in [
            (
                c1,
                "Stockout Risk",
                result["stockout_risk"]
            ),
            (
                c2,
                "Overstock Risk",
                result["overstock_risk"]
            )
        ]:

            message = f"{label}: {risk}"

            if risk == "High":
                column.error(message)
            elif risk == "Medium":
                column.warning(message)
            else:
                column.success(message)

        st.subheader("Business Recommendation")

        st.info(result["recommendation"])

        st.caption(
            "Risk levels are rule-based indicators. "
            "Pending orders are assumed to arrive "
            "within the relevant lead time."
        )

        display_forecast(result)

        summary = {
            key: value
            for key, value in result.items()
            if key != "forecast"
        }

        st.download_button(
            "Download Inventory Report",
            data=pd.DataFrame(
                [summary]
            ).to_csv(index=False),
            file_name="inventory_plan.csv",
            mime="text/csv"
        )


# INSIGHTS PAGE
elif page == "📊 Insights & Analytics":

    st.title("Insights & Analytics")

    st.subheader("Model Performance Comparison")

    metrics = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest",
            "Gradient Boosting",
            "LSTM"
        ],
        "MAE": [
            6.9115, 6.3637, 6.6729, 7.1828
        ],
        "RMSE": [
            9.0321, 8.3021, 8.7352, 9.4322
        ],
        "R2": [
            0.9181, 0.9308, 0.9234, 0.9106
        ]
    })

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("MAE Comparison")

        st.bar_chart(
            metrics.set_index("Model")["MAE"],
            color="#14B8A6"
        )

    with c2:

        st.subheader("R² Comparison")

        st.bar_chart(
            metrics.set_index("Model")["R2"],
            color="#8B5CF6"
        )

    st.success(
        "Random Forest achieved the best "
        "reported evaluation performance."
    )

    st.caption(
        "These are recorded one-day-ahead test "
        "metrics. LSTM used a smaller training "
        "sample. Multi-day accuracy has not "
        "yet been independently evaluated."
    )

    st.subheader("Feature Importance")

    image_path = (
        ROOT / "reports/feature_importance.png"
    )

    if image_path.exists():

        st.image(
            str(image_path),
            use_container_width=True
        )

    st.info(
        "Rolling Mean 7 and Lag 7 were the "
        "most influential Random Forest features "
        "in the existing evaluation report."
    )


# ABOUT PAGE
elif page == "ℹ️ About":

    st.title("About StockSense")

    st.markdown("""
    ### Project Objective

    StockSense combines machine learning,
    deep learning and inventory planning
    to support retail demand forecasting
    and replenishment decisions.

    ### Technology Stack

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest
    - PyTorch and LSTM
    - FastAPI and Uvicorn
    - Streamlit
    - Joblib

    ### Methodology

    1. Historical sales preprocessing
    2. Feature engineering
    3. Chronological train-test splitting
    4. ML and DL model training
    5. Recursive demand forecasting
    6. Inventory replenishment calculations
    7. API-based application integration

    ### Limitations

    - Historical dataset ends in December 2017.
    - Inventory quantities are user-provided.
    - Risk classifications are heuristic.
    - Multi-day forecast accuracy requires
      additional validation.
    - Custom historical data upload is not
      yet implemented.
    """)

    st.caption("StockSense | Version 1.0")


# Footer
st.divider()

st.caption(
    "StockSense © 2026 | "
    "Retail Demand Forecasting & Inventory Planning"
)
