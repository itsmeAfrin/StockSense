
import pandas as pd
import os

# Create reports folder if it does not exist
os.makedirs("reports", exist_ok=True)

# Model performance results
model_results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "MAE": [6.9115, 6.3637, 6.6729],
    "RMSE": [9.0321, 8.3021, 8.7352],
    "R2": [0.9181, 0.9308, 0.9234]
})

# Identify the best model
best_model = model_results.loc[
    model_results["MAE"].idxmin()
]

# Load inventory replenishment results
inventory = pd.read_csv(
    "reports/inventory_replenishment.csv"
)

# Replenishment statistics
total_products = len(inventory)

reorder_required = (
    inventory["reorder_status"] == "Reorder Required"
).sum()

stock_sufficient = (
    inventory["reorder_status"] == "Stock Sufficient"
).sum()

# Load feature importance chart data
# Note: The chart itself is already saved separately.
feature_findings = [
    "rolling_mean_7: 40.46%",
    "lag_7: 38.77%",
    "lag_14: 6.59%",
    "rolling_mean_28: 5.51%",
    "lag_28: 4.40%"
]

# Generate report
report = f"""
STOCKSENSE
MODEL EVALUATION AND BUSINESS INSIGHTS REPORT

1. PROJECT OVERVIEW

StockSense is a retail demand forecasting and inventory
replenishment planning project using machine learning.

The objective is to forecast product demand and use the
predictions to support inventory replenishment decisions.

2. MODEL PERFORMANCE COMPARISON

{model_results.to_string(index=False)}

3. BEST PERFORMING MODEL

Selected Model: {best_model['Model']}

MAE: {best_model['MAE']}
RMSE: {best_model['RMSE']}
R2 Score: {best_model['R2']}

Random Forest achieved the lowest MAE and RMSE and the
highest R2 score among the three evaluated models.

4. IMPORTANT FEATURES

Top features influencing Random Forest predictions:

{chr(10).join(feature_findings)}

These values represent model feature importance,
not causal relationships.

5. INVENTORY REPLENISHMENT RESULTS

Total store-item combinations: {total_products}

Products requiring replenishment: {reorder_required}

Products with sufficient inventory: {stock_sufficient}

Lead time assumption: 7 days
Service level assumption: 95%
Current inventory assumption: 6 days of average demand

6. BUSINESS INSIGHTS

- Historical demand patterns are useful for forecasting.
- Random Forest performed best among the evaluated models.
- Demand variability is incorporated into safety stock.
- Reorder points help identify when replenishment is needed.
- Suggested order quantities support inventory planning.

7. LIMITATIONS

- The dataset contains historical sales, not actual inventory.
- Supplier lead times are assumed to be 7 days.
- Current inventory is simulated using 6 days of average demand.
- Replenishment results are illustrative, not actual purchase orders.
- Predictions use historical sales information available up to
  each test date for rolling one-day-ahead forecasting.

8. CONCLUSION

The StockSense prototype demonstrates how machine learning
can support retail demand forecasting and inventory planning.

Random Forest was the best-performing model in this experiment.
The replenishment module translates predicted demand into
illustrative reorder recommendations.

"""

# Save report
report_path = "reports/model_evaluation_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

# Display report
print(report)

print("\nReport saved successfully:", report_path)
