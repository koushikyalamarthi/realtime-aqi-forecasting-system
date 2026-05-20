
import json
import pickle
import torch
import pandas as pd
import numpy as np

from model import TCTNet
from preprocess import AQIPreprocessor

# ---------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------


# LOAD FEATURE NAMES FIRST

with open("feature_names.json") as f:
    feature_cols = json.load(f)

N_FEATURES = len(feature_cols)

print("Model feature count:", N_FEATURES)

# INITIALISE MODEL

model = TCTNet(
    n_features=N_FEATURES,
    seq_len=72,
    horizon=24
)


checkpoint = torch.load(
    "best_model.pt",
    map_location="cpu"
)

model.load_state_dict(
    checkpoint["model"]
)


model.eval()

# ---------------------------------------------------
# LOAD SCALERS + FEATURE NAMES
# ---------------------------------------------------

with open("scaler_features.pkl", "rb") as f:
    scaler_X = pickle.load(f)

with open("scaler_aqi.pkl", "rb") as f:
    scaler_y = pickle.load(f)

with open("feature_names.json") as f:
    feature_cols = json.load(f)

# ---------------------------------------------------
# INFERENCE
# ---------------------------------------------------

def run_inference(history):

    df = pd.DataFrame(history)

    df["unix_ts"] = df["timestamp"]

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="s"
    )

    # temporary csv
    temp_csv = "temp_live_data.csv"
    df.to_csv(temp_csv, index=False)

    # RUN REAL PREPROCESSING PIPELINE
    preprocessor = AQIPreprocessor(temp_csv)

    processed_df = (
        preprocessor
        .load()
        .clean()
        .engineer_features()
        .df
    )

    # SELECT EXACT TRAIN FEATURES
    X = processed_df[feature_cols].values.astype(np.float32)

    # SCALE FEATURES
    X_scaled = scaler_X.transform(X)

    # TAKE LAST 72 HOURS
    X_window = X_scaled[-72:]

    X_tensor = torch.tensor(
        X_window,
        dtype=torch.float32
    ).unsqueeze(0)

    # MODEL INFERENCE
    with torch.no_grad():
        pred_scaled = model(X_tensor).numpy().flatten()

    # INVERSE SCALE
    pred = scaler_y.inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).flatten()

    return pred.tolist()


