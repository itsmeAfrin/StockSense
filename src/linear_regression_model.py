import pandas as pd


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load training and testing datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

print("Datasets loaded successfully!")

print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)


# Define input features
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

# Separate features and target
X_train = train_df[features]
y_train = train_df["sales"]

X_test = test_df[features]
y_test = test_df["sales"]

print("\nModel input preparation completed!")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# Identify categorical and numerical columns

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


# Create preprocessing pipeline

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", StandardScaler(), numerical_features)
    ]
)

print("\nPreprocessing pipeline created successfully!")


# Create Linear Regression model pipeline

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

print("\nLinear Regression model pipeline created successfully!")


# Train the Linear Regression model

print("\nStarting Linear Regression model training...")

model.fit(X_train, y_train)

print("Linear Regression model trained successfully!")


# Generate predictions on testing data

print("\nGenerating sales predictions...")

y_pred = model.predict(X_test)

print("Predictions generated successfully!")

print("\nFirst 10 actual sales:")
print(y_test.head(10).values)

print("\nFirst 10 predicted sales:")
print(y_pred[:10])



# Evaluate model performance

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R2): {r2:.4f}")

print("======================================")