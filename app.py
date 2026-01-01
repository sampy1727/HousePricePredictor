from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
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


@st.cache_resource
def _load_artifacts() -> tuple[object, dict]:
    project_dir = Path(__file__).resolve().parent
    artifacts_dir = project_dir / "artifacts"
    model_path = artifacts_dir / "model.pt"
    preproc_path = artifacts_dir / "preprocessor.joblib"

    if not model_path.exists() or not preproc_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {artifacts_dir}. Expected columns: location,total_sqft,bath,bhk,price"
        )

    preprocessor = joblib.load(preproc_path)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    return preprocessor, checkpoint


def _get_locations_from_preprocessor(preprocessor: object) -> list[str]:
    if not hasattr(preprocessor, "named_transformers_"):
        return []
    named = preprocessor.named_transformers_
    cat = getattr(named, "cat", None)
    if cat is None:
        try:
            cat = named["cat"]
        except Exception:
            cat = None
    if cat is None or not hasattr(cat, "categories_"):
        return []
    cats = cat.categories_[0]
    return sorted([str(x) for x in cats])


def main() -> None:
    st.set_page_config(page_title="House Price Predictor", layout="centered")
    st.title("House Price Predictor")

    try:
        preprocessor, checkpoint = _load_artifacts()
    except Exception as e:
        st.error(str(e))
        st.stop()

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

    locations = _get_locations_from_preprocessor(preprocessor)
    if not locations:
        locations = ["Unknown"]

    with st.sidebar:
        st.subheader("Model info")
        st.write(f"sklearn (train): {checkpoint.get('sklearn_version', 'unknown')}")
        st.write(f"torch (train): {checkpoint.get('torch_version', 'unknown')}")
        st.write(f"Features: {len(checkpoint.get('feature_names', []))}")

    col1, col2 = st.columns(2)

    with col1:
        location = st.selectbox("Location", options=locations, index=0)
        total_sqft = st.number_input("Total Sqft", min_value=1.0, value=1000.0, step=10.0)

    with col2:
        bath = st.number_input("Bathrooms", min_value=0.0, value=2.0, step=1.0)
        bhk = st.number_input("BHK", min_value=0, value=2, step=1)

    if st.button("Predict", type="primary"):
        price_per_sqft = float(total_sqft) / 1000  # rough proxy
        bhk_per_sqft = int(bhk) / float(total_sqft)
        bath_per_sqft = float(bath) / float(total_sqft)
        row = pd.DataFrame(
            [{
                "location": location,
                "total_sqft": float(total_sqft),
                "bath": float(bath),
                "bhk": int(bhk),
                "price_per_sqft": price_per_sqft,
                "bhk_per_sqft": bhk_per_sqft,
                "bath_per_sqft": bath_per_sqft,
            }]
        )

        try:
            x_proc = preprocessor.transform(row)
        except Exception as e:
            st.error(f"Preprocessing failed: {e}")
            st.stop()

        x_t = torch.from_numpy(np.asarray(x_proc, dtype=np.float32))

        with torch.no_grad():
            pred = float(model(x_t).item())

        st.subheader("Prediction")
        st.metric(label="Predicted Price", value=f"{pred:.2f} lakhs")
        st.caption("Price is in lakhs (INR), matching the training dataset.")


if __name__ == "__main__":
    main()
