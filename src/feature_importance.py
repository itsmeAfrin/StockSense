import matplotlib
matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import os

# Load trained Random Forest model
model = joblib.load("data/processed/random_forest_model.pkl")

# Get feature importance from the Random Forest estimator
rf_model = model.named_steps["model"]
preprocessor = model.named_steps["preprocessor"]

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Get importance scores
importance = rf_model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
top_features = importance_df.head(15)

print("\nTOP 15 IMPORTANT FEATURES")
print(top_features.to_string(index=False))

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Plot feature importance
plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Random Forest - Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300
)

plt.close()

print("\nFeature importance chart saved successfully!")