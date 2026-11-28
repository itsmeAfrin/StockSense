
import pandas as pd
import joblib
import numpy as np
import os

# Load test data
test_df = pd.read_csv("data/processed/test_data.csv")

# Load trained Random Forest model
model = joblib.load("data/processed/random_forest_model.pkl")

# Select features
features = [
    "store", "item", "year", "month", "day",
    "day_of_week", "is_weekend",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28"
]

X_test = test_df[features]

# Generate demand predictions
test_df["predicted_demand"] = model.predict(X_test)

# Ensure demand is non-negative
test_df["predicted_demand"] = test_df["predicted_demand"].clip(lower=0)

# Business assumptions
LEAD_TIME_DAYS = 7
SERVICE_LEVEL_Z = 1.645  # 95% service level
CURRENT_INVENTORY_DAYS = 6

# Calculate demand statistics for each store-item combination
summary = test_df.groupby(["store", "item"]).agg(
    average_daily_demand=("predicted_demand", "mean"),
    demand_std=("predicted_demand", "std")
).reset_index()

# Handle cases where standard deviation is missing
summary["demand_std"] = summary["demand_std"].fillna(0)

# Calculate lead-time demand
summary["lead_time_demand"] = (
    summary["average_daily_demand"] * LEAD_TIME_DAYS
)

# Calculate variability-based safety stock
summary["safety_stock"] = (
    SERVICE_LEVEL_Z
    * summary["demand_std"]
    * np.sqrt(LEAD_TIME_DAYS)
)

# Calculate reorder point
summary["reorder_point"] = (
    summary["lead_time_demand"] + summary["safety_stock"]
)

# Illustrative current inventory assumption
summary["current_inventory"] = (
    summary["average_daily_demand"] * CURRENT_INVENTORY_DAYS
).round().astype(int)

# Calculate suggested order quantity
summary["suggested_order_quantity"] = (
    summary["reorder_point"] - summary["current_inventory"]
).clip(lower=0).apply(np.ceil).astype(int)

# Determine replenishment status
summary["reorder_status"] = np.where(
    summary["current_inventory"] <= summary["reorder_point"],
    "Reorder Required",
    "Stock Sufficient"
)

# Round values for readability
numeric_columns = [
    "average_daily_demand",
    "demand_std",
    "lead_time_demand",
    "safety_stock",
    "reorder_point"
]

summary[numeric_columns] = summary[numeric_columns].round(2)

# Save results
os.makedirs("reports", exist_ok=True)

summary.to_csv(
    "reports/inventory_replenishment.csv",
    index=False
)

# Display summary
print("\nINVENTORY REPLENISHMENT SUMMARY")
print(summary.head(10).to_string(index=False))

print("\nTotal store-item combinations:", len(summary))

print(
    "Items requiring replenishment:",
    (summary["reorder_status"] == "Reorder Required").sum()
)

print(
    "Items with sufficient inventory:",
    (summary["reorder_status"] == "Stock Sufficient").sum()
)

print("\nInventory replenishment report saved successfully!")
