import pandas as pd

# Load the dataset
df = pd.read_csv("data/raw/train.csv")

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Sort data by store, item and date
df = df.sort_values(
    by=["store", "item", "date"]
).reset_index(drop=True)

# Display dataset information
print("Dataset loaded successfully!")
print("Shape:", df.shape)
print("\nFirst 5 records:")
print(df.head())

print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())

print("\nStore-item combinations:", df.groupby(["store", "item"]).ngroups)



# Create calendar features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

print("\nCalendar features created!")

print(
    df[["date", "year", "month", "day",
        "day_of_week", "is_weekend"]].head(10)
)


# Create lag features
lag_days = [1, 7, 14, 28]

for lag in lag_days:
    df[f"lag_{lag}"] = (
        df.groupby(["store", "item"])["sales"].shift(lag)
    )

print("\nLag features created!")

print(
    df[["date", "store", "item", "sales",
        "lag_1", "lag_7", "lag_14", "lag_28"]].head(35)
)




# Create rolling average features
df["rolling_mean_7"] = (
    df.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(window=7).mean())
)

df["rolling_mean_28"] = (
    df.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(window=28).mean())
)

print("\nRolling average features created!")

print(
    df[["date", "store", "item", "sales",
        "rolling_mean_7", "rolling_mean_28"]].iloc[25:35]
)

print("\nMissing values in engineered features:")
print(df.isnull().sum())


# Remove rows with missing engineered features
df = df.dropna().reset_index(drop=True)

print("\nMissing historical rows removed!")
print("Updated dataset shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nFirst 5 prepared records:")
print(df.head())




# Save processed dataset
output_path = "data/processed/stock_demand_features.csv"

df.to_csv(output_path, index=False)

print("\nProcessed dataset saved successfully!")
print("Saved location:", output_path)
print("Final dataset shape:", df.shape)






# Save processed dataset
import os

os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/stock_demand_features.csv"

df.to_csv(output_path, index=False)

print("\nProcessed dataset saved successfully!")
print("Saved location:", output_path)
print("Final dataset shape:", df.shape)