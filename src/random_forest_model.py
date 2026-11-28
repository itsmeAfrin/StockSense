
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load training and testing datasets

train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

print("Datasets loaded successfully!")
print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)


# 2. Define input features

features = [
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


# 3. Separate input features and target variable

X_train = train_df[features]
y_train = train_df["sales"]

X_test = test_df[features]
y_test = test_df["sales"]

print("\nModel input preparation completed!")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# 4. Identify categorical and numerical features

categorical_features = ["store", "item"]

numerical_features = [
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

print("\nCategorical features:", categorical_features)
print("Numerical features:", numerical_features)


# 5. Create preprocessing pipeline

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

print("\nPreprocessing pipeline created successfully!")


# 6. Create Random Forest model

random_forest = RandomForestRegressor(
    n_estimators=30,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features=0.7,
    random_state=42,
    n_jobs=-1
)


# 7. Create complete model pipeline

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", random_forest)
    ]
)

print("\nRandom Forest model pipeline created successfully!")


# 8. Train Random Forest model

print("\nStarting Random Forest model training...")

model_pipeline.fit(X_train, y_train)

print("Random Forest model trained successfully!")


# 9. Generate sales predictions

print("\nGenerating sales predictions...")

y_pred = model_pipeline.predict(X_test)

print("Predictions generated successfully!")


# 10. Display actual and predicted sales

print("\nFirst 10 actual sales:")
print(y_test.head(10).values)

print("\nFirst 10 predicted sales:")
print(y_pred[:10].round(2))


# 11. Evaluate Random Forest model

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(y_test, y_pred) ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========== RANDOM FOREST MODEL EVALUATION ==========")

print("Mean Absolute Error (MAE):", round(mae, 4))

print("Root Mean Squared Error (RMSE):", round(rmse, 4))

print("R-squared (R2):", round(r2, 4))

print("====================================================")


# 12. Save trained Random Forest model

joblib.dump(
    model_pipeline,
    "data/processed/random_forest_model.pkl"
)

print("\nRandom Forest model saved successfully!")
print("Saved location: data/processed/random_forest_model.pkl")
