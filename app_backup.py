
import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="StockSense Dashboard",
    page_icon="📦",
    layout="wide"
)

# Dashboard title
st.title("📦 StockSense")
st.subheader("Retail Demand Forecasting & Inventory Optimization")

st.markdown("---")

# Model performance data
model_results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "MAE": [6.9115, 6.3637, 6.6729],
    "RMSE": [9.0321, 8.3021, 8.7352],
    "R2 Score": [0.9181, 0.9308, 0.9234]
})

# Key metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Best Model", "Random Forest")

with col2:
    st.metric("MAE", "6.3637")

with col3:
    st.metric("R² Score", "93.08%")

st.markdown("---")

# Model comparison
st.header("Model Performance Comparison")

st.dataframe(
    model_results,
    use_container_width=True,
    hide_index=True
)

# Model performance chart
st.subheader("MAE Comparison")

st.bar_chart(
    model_results.set_index("Model")["MAE"]
)

st.subheader("RMSE Comparison")

st.bar_chart(
    model_results.set_index("Model")["RMSE"]
)

st.subheader("R² Score Comparison")

st.bar_chart(
    model_results.set_index("Model")["R2 Score"]
)



# Inventory Replenishment Section
st.markdown("---")
st.header("Inventory Replenishment Analysis")

# Load replenishment report
inventory_df = pd.read_csv(
    "reports/inventory_replenishment.csv"
)

# Calculate inventory KPIs
total_items = len(inventory_df)

reorder_items = (
    inventory_df["reorder_status"] == "Reorder Required"
).sum()

sufficient_items = (
    inventory_df["reorder_status"] == "Stock Sufficient"
).sum()

total_order_quantity = inventory_df[
    "suggested_order_quantity"
].sum()

# Display KPI cards
col1, col2, col3, col4 = st.columns(4)

col1.metric("Store-Item Combinations", total_items)
col2.metric("Reorder Required", reorder_items)
col3.metric("Stock Sufficient", sufficient_items)
col4.metric("Suggested Order Quantity", f"{total_order_quantity:,}")

# Display inventory data
st.subheader("Replenishment Recommendations")

st.dataframe(
    inventory_df,
    use_container_width=True,
    hide_index=True
)

# Reorder status chart
st.subheader("Inventory Status")

status_data = inventory_df["reorder_status"].value_counts()

st.bar_chart(status_data)

# Store-wise replenishment
st.subheader("Store-wise Suggested Order Quantity")

store_summary = inventory_df.groupby("store")[
    "suggested_order_quantity"
].sum()

st.bar_chart(store_summary)



# --------------------------------
# DEMAND TREND ANALYSIS
# --------------------------------

st.markdown("---")
st.header("Demand Trend Analysis")

@st.cache_data
def load_sales_data():
    df = pd.read_csv("data/raw/train.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

sales_df = load_sales_data()

col1, col2 = st.columns(2)

with col1:
    selected_store = st.selectbox(
        "Select Store",
        sorted(sales_df["store"].unique())
    )

with col2:
    selected_item = st.selectbox(
        "Select Item",
        sorted(sales_df["item"].unique())
    )

filtered_sales = sales_df[
    (sales_df["store"] == selected_store) &
    (sales_df["item"] == selected_item)
].sort_values("date")

st.subheader(
    f"Sales Trend — Store {selected_store}, Item {selected_item}"
)

st.line_chart(
    filtered_sales.set_index("date")["sales"]
)

# Monthly demand trend
monthly_sales = (
    filtered_sales
    .set_index("date")["sales"]
    .resample("ME")
    .sum()
)

st.subheader("Monthly Sales Trend")
st.line_chart(monthly_sales)


# --------------------------------
# FEATURE IMPORTANCE
# --------------------------------

st.markdown("---")
st.header("Random Forest Feature Importance")

st.image(
    "reports/feature_importance.png",
    caption="Random Forest Feature Importance",
    use_container_width=True
)

st.markdown("""
**Key finding:**

- Rolling Mean 7 is the most influential feature.
- Lag 7 is the second most influential feature.
- Recent historical sales patterns strongly influence
  the model's demand predictions.
""")
