import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import os
import pandas as pd

# Model evaluation results
results = {
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "MAE": [6.9115, 6.3637, 6.6729],
    "RMSE": [9.0321, 8.3021, 8.7352],
    "R2": [0.9181, 0.9308, 0.9234]
}

df = pd.DataFrame(results)

# Create reports folder if it doesn't exist
os.makedirs("reports", exist_ok=True)

# Display comparison table
print("\nMODEL PERFORMANCE COMPARISON")
print(df.to_string(index=False))


# Function to create and save charts
def create_chart(metric, title, filename):
    plt.figure(figsize=(9, 5))

    bars = plt.bar(df["Model"], df[metric])

    plt.title(title)
    plt.ylabel(metric)
    plt.xlabel("Machine Learning Models")
    plt.xticks(rotation=15)

    for bar in bars:
        value = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.4f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(f"reports/{filename}", dpi=300)
    plt.close()


# Generate individual charts
create_chart("MAE", "Model Comparison - MAE", "mae_comparison.png")
create_chart("RMSE", "Model Comparison - RMSE", "rmse_comparison.png")
create_chart("R2", "Model Comparison - R-Squared", "r2_comparison.png")

print("\nAll comparison charts saved in the reports folder!")