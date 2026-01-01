from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], dropout: float) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        in_features = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = h
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class MLPRegressorBatchNorm(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _accuracy_within_percent(y_true: np.ndarray, y_pred: np.ndarray, percent: float = 10.0) -> float:
    """Percentage of predictions within ±percent% of the true value."""
    lower = y_true * (1 - percent / 100)
    upper = y_true * (1 + percent / 100)
    within = np.logical_and(y_pred >= lower, y_pred <= upper)
    return float(100.0 * np.mean(within))


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "Bengaluru_House_Data.csv"
    artifacts_dir = project_dir / "artifacts"
    model_path = artifacts_dir / "model.pt"
    preproc_path = artifacts_dir / "preprocessor.joblib"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if not model_path.exists() or not preproc_path.exists():
        raise FileNotFoundError(f"Artifacts not found. Run train.py first.")

    df = pd.read_csv(data_path)
    required_cols = ["location", "total_sqft", "bath", "bhk", "price"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()
    df["location"] = df["location"].astype(str).str.strip().replace({"": "Unknown"})

    def _parse_total_sqft(value: object) -> float:
        if pd.isna(value):
            return float("nan")
        s = str(value)
        nums = re.findall(r"\d+(?:\.\d+)?", s)
        if len(nums) == 2:
            return (float(nums[0]) + float(nums[1])) / 2
        return float(nums[0])

    df["total_sqft"] = df["total_sqft"].apply(_parse_total_sqft)
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
    df["bhk"] = pd.to_numeric(df["bhk"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    df["price_per_sqft"] = df["price"] / df["total_sqft"]
    df["bhk_per_sqft"] = df["bhk"] / df["total_sqft"]
    df["bath_per_sqft"] = df["bath"] / df["total_sqft"]

    X = df[["location", "total_sqft", "bath", "bhk", "price_per_sqft", "bhk_per_sqft", "bath_per_sqft"]]
    y = df["price"].astype(np.float32).to_numpy()

    preprocessor = joblib.load(preproc_path)
    X_proc = preprocessor.transform(X)

    X_t = torch.from_numpy(np.asarray(X_proc, dtype=np.float32))

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    input_dim = int(checkpoint["input_dim"])
    model_type = checkpoint.get("model_type", "MLPRegressor")

    if model_type == "MLPRegressorBatchNorm":
        model = MLPRegressorBatchNorm(input_dim=input_dim)
    else:
        hidden_dims = tuple(int(x) for x in checkpoint.get("hidden_dims", (128, 64)))
        dropout = float(checkpoint.get("dropout", 0.0))
        model = MLPRegressor(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()

    rmse = _rmse(y, y_pred)
    mae = float(mean_absolute_error(y, y_pred))
    r2 = float(r2_score(y, y_pred))
    acc_5 = _accuracy_within_percent(y, y_pred, percent=5.0)
    acc_10 = _accuracy_within_percent(y, y_pred, percent=10.0)
    acc_20 = _accuracy_within_percent(y, y_pred, percent=20.0)

    print("\n=== Test set metrics ===")
    print(f"RMSE: {rmse:.4f} lakhs")
    print(f"MAE:  {mae:.4f} lakhs")
    print(f"R²:   {r2:.4f}")
    print("\nAccuracy (within % of true value):")
    print(f"±5%:  {acc_5:.2f}%")
    print(f"±10%: {acc_10:.2f}%")
    print(f"±20%: {acc_20:.2f}%")
    print("\nInterpretation:")
    print("- RMSE/MAE are in lakhs (same unit as the target).")
    print("- R² close to 1.0 indicates better fit; 0.0 means no linear relationship.")
    print("- Accuracy % shows how many predictions fall within the given tolerance.")


if __name__ == "__main__":
    main()
