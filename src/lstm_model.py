
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Configuration
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/train.csv"
MODEL_PATH = ROOT / "data/processed/lstm_model.pt"
REPORT_PATH = ROOT / "reports/lstm_evaluation.txt"

SEQUENCE_LENGTH = 28
HIDDEN_SIZE = 32
BATCH_SIZE = 256
EPOCHS = 5
LEARNING_RATE = 0.001

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)

DEVICE = torch.device("cpu")


# LSTM architecture
class DemandLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


def main():

    start_time = time.time()

    print("Loading retail sales dataset...", flush=True)

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        ["store", "item", "date"]
    ).reset_index(drop=True)

    cutoff = pd.Timestamp("2017-01-01")

    # Normalize using training data only
    train_sales = df.loc[
        df["date"] < cutoff, "sales"
    ]

    mean = float(train_sales.mean())
    std = float(train_sales.std())

    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid training standard deviation")

    train_x, train_y = [], []
    test_x, test_y = [], []

    print("Preparing time-series sequences...", flush=True)

    for _, group in df.groupby(["store", "item"]):

        sales = group["sales"].to_numpy(
            dtype=np.float32
        )

        dates = group["date"].to_numpy()

        normalized = (sales - mean) / std

        if len(sales) <= SEQUENCE_LENGTH:
            continue

        windows = np.lib.stride_tricks.sliding_window_view(
            normalized, SEQUENCE_LENGTH + 1
        )

        x = windows[:, :-1]
        y = windows[:, -1]

        target_dates = dates[SEQUENCE_LENGTH:]

        train_mask = target_dates < np.datetime64(cutoff)
        test_mask = ~train_mask

        train_x.append(x[train_mask])
        train_y.append(y[train_mask])

        test_x.append(x[test_mask])
        test_y.append(y[test_mask])

    X_train = np.concatenate(train_x).astype(np.float32)
    y_train = np.concatenate(train_y).astype(np.float32)

    X_test = np.concatenate(test_x).astype(np.float32)
    y_test = np.concatenate(test_y).astype(np.float32)

    # Limit initial training size for CPU
    max_samples = 100000

    if len(X_train) > max_samples:

        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(X_train),
            size=max_samples,
            replace=False
        )

        X_train = X_train[indices]
        y_train = y_train[indices]

    print("Training samples:", len(X_train), flush=True)
    print("Testing samples:", len(X_test), flush=True)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train).unsqueeze(-1),
        torch.from_numpy(y_train).unsqueeze(-1)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    model = DemandLSTM().to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nStarting LSTM training...", flush=True)

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {average_loss:.6f}",
            flush=True
        )

    # Evaluate on unseen test targets
    model.eval()

    predictions = []

    test_tensor = torch.from_numpy(
        X_test
    ).unsqueeze(-1)

    print("\nEvaluating LSTM model...", flush=True)

    with torch.no_grad():

        for batch in test_tensor.split(512):

            output = model(batch.to(DEVICE))

            predictions.append(
                output.cpu().numpy().reshape(-1)
            )

    predictions = np.concatenate(predictions)

    predicted_sales = np.maximum(
        predictions * std + mean, 0
    )

    actual_sales = y_test * std + mean

    mae = mean_absolute_error(
        actual_sales, predicted_sales
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_sales, predicted_sales
        )
    )

    r2 = r2_score(
        actual_sales, predicted_sales
    )

    # Save model and normalization parameters
    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "sequence_length": SEQUENCE_LENGTH,
            "hidden_size": HIDDEN_SIZE
        },
        MODEL_PATH
    )

    elapsed = (time.time() - start_time) / 60

    report = (
        "STOCKSENSE - LSTM EVALUATION\n"
        "============================\n"
        f"Training samples: {len(X_train)}\n"
        f"Testing samples: {len(X_test)}\n"
        f"Sequence length: {SEQUENCE_LENGTH}\n"
        f"Epochs: {EPOCHS}\n"
        f"MAE: {mae:.4f}\n"
        f"RMSE: {rmse:.4f}\n"
        f"R2 Score: {r2:.4f}\n"
        f"Execution time: {elapsed:.2f} minutes\n"
    )

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        report, encoding="utf-8"
    )

    print("\n" + report)

    print("Model saved:", MODEL_PATH)
    print("Report saved:", REPORT_PATH)
    print("LSTM training completed successfully!")


if __name__ == "__main__":
    main()
