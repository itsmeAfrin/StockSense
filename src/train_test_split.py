import pandas as pd

# Load processed dataset
df = pd.read_csv("data/processed/stock_demand_features.csv")

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Chronological split
train_df = df[df["date"] <= "2016-12-31"].copy()
test_df = df[df["date"] >= "2017-01-01"].copy()

# Display split details
print("Training dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

print("\nTraining date range:")
print(train_df["date"].min(), "to", train_df["date"].max())

print("\nTesting date range:")
print(test_df["date"].min(), "to", test_df["date"].max())



# Define input features and target variable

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

target = "sales"

# Training inputs and target
X_train = train_df[features]
y_train = train_df[target]

# Testing inputs and target
X_test = test_df[features]
y_test = test_df[target]

print("\nModel input preparation completed!")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)



# Save training and testing datasets

train_df.to_csv(
    "data/processed/train_data.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test_data.csv",
    index=False
)

print("\nTraining and testing datasets saved successfully!")