from __future__ import annotations

import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    test_size: float = 0.2
    batch_size: int = 32
    max_epochs: int = 800
    lr: float = 5e-4
    weight_decay: float = 1e-5
    patience: int = 50
    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.1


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


def _set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def _parse_total_sqft(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    s = str(value)
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if len(nums) == 2:
        return (float(nums[0]) + float(nums[1])) / 2
    return float(nums[0])


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def main() -> None:
    cfg = TrainConfig()
    _set_reproducibility(cfg.seed)

    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "Bengaluru_House_Data.csv"
    artifacts_dir = project_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Expected columns: location,total_sqft,bath,bhk,price"
        )

    df = pd.read_csv(data_path)

    required_cols = ["location", "total_sqft", "bath", "bhk", "price"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    df = df.copy()
    df["location"] = df["location"].astype(str).str.strip().replace({"": "Unknown"})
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

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.seed
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["total_sqft", "bath", "bhk", "price_per_sqft", "bhk_per_sqft", "bath_per_sqft"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["location"],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)

    X_train_t = torch.from_numpy(np.asarray(X_train_proc, dtype=np.float32))
    y_train_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    X_val_t = torch.from_numpy(np.asarray(X_val_proc, dtype=np.float32))
    y_val_t = torch.from_numpy(np.asarray(y_val, dtype=np.float32))

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=cfg.batch_size, shuffle=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = X_train_t.shape[1]
    model = MLPRegressorBatchNorm(input_dim=input_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improve = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t.to(device)).cpu().numpy()
        val_rmse = _rmse(y_val, val_pred)

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if epoch % 20 == 0 or epoch == 1:
            val_mae = float(np.mean(np.abs(y_val - val_pred)))
            print(f"Epoch {epoch:4d} | val_rmse={val_rmse:.4f} | val_mae={val_mae:.4f}")

        if epochs_without_improve >= cfg.patience:
            print(f"Early stopping at epoch {epoch}. Best val_rmse={best_val_rmse:.4f}")
            break

    if best_state is None:
        raise RuntimeError("Training failed: no best model state captured")

    model.load_state_dict(best_state)

    model_path = artifacts_dir / "model.pt"
    preproc_path = artifacts_dir / "preprocessor.joblib"

    joblib.dump(preprocessor, preproc_path)

    feature_names = preprocessor.get_feature_names_out().tolist()

    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": int(input_dim),
        "model_type": "MLPRegressorBatchNorm",
        "feature_names": feature_names,
        "config": asdict(cfg),
        "sklearn_version": __import__("sklearn").__version__,
        "torch_version": torch.__version__,
        "best_val_rmse": float(best_val_rmse),
        "seed": int(cfg.seed),
    }

    torch.save(checkpoint, model_path)

    print(f"Saved preprocessor to: {preproc_path}")
    print(f"Saved model to:       {model_path}")
    print(f"Best validation RMSE: {best_val_rmse:.4f}")


if __name__ == "__main__":
    main()
