"""
==============================================================================
AQI Dataset — Preprocessing & Feature Engineering Pipeline
==============================================================================
Author  : Deep Learning Research Team
Purpose : Load raw CSV, clean it, engineer temporal + rolling features,
          apply scalers, and produce train/val/test split-ready artefacts.

Outputs saved to data/processed/:
  - aqi_processed.csv          (full feature-engineered dataframe)
  - scaler_features.pkl        (StandardScaler for input features)
  - scaler_aqi.pkl             (MinMaxScaler for target AQI)
  - feature_names.json         (ordered list of feature column names)
  - split_indices.json         (train/val/test boundary indices)
==============================================================================
"""

import json
import logging
import pickle
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import KNNImputer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
POLLUTANTS = ["co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"]
TARGET_COL = "aqi"
ROLLING_WINDOWS = [3, 6, 12, 24, 48]     # hours
LAG_HOURS      = [1, 2, 3, 6, 12, 24, 48]

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15  (remainder)


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

class AQIPreprocessor:
    """
    End-to-end preprocessing pipeline for hourly AQI time-series data.
    """

    def __init__(self, input_csv: str, output_dir: str = "data/processed"):
        self.input_csv  = Path(input_csv)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.df: pd.DataFrame = None
        self.feature_cols: list[str] = []
        self.scaler_X = StandardScaler()
        self.scaler_y = MinMaxScaler(feature_range=(0, 1))

    # ------------------------------------------------------------------
    # 1. Load
    # ------------------------------------------------------------------
    def load(self) -> "AQIPreprocessor":
        log.info("Loading raw CSV: %s", self.input_csv)
        self.df = pd.read_csv(self.input_csv, parse_dates=["timestamp"])
        self.df.sort_values("timestamp", inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        log.info("  Shape: %s", self.df.shape)
        return self

    # ------------------------------------------------------------------
    # 2. Clean
    # ------------------------------------------------------------------
    def clean(self) -> "AQIPreprocessor":
        log.info("Cleaning dataset …")

        # Drop full duplicates on timestamp
        before = len(self.df)
        self.df.drop_duplicates(subset=["unix_ts"], inplace=True)
        log.info("  Dropped %d duplicate timestamps", before - len(self.df))

        # Enforce hourly grid (forward-fill short gaps ≤2 h, KNN for rest)
        self.df.set_index("timestamp", inplace=True)
        full_range = pd.date_range(
            start=self.df.index.min(),
            end=self.df.index.max(),
            freq="1h",
        )
        self.df = self.df.reindex(full_range)
        self.df.index.name = "timestamp"

        # Small forward-fill for ≤2 consecutive gaps
        self.df[POLLUTANTS + [TARGET_COL]] = (
            self.df[POLLUTANTS + [TARGET_COL]]
            .ffill(limit=2)
        )

        # KNN imputation for remaining gaps
        imputer = KNNImputer(n_neighbors=5)
        cols_to_impute = POLLUTANTS + [TARGET_COL]
        self.df[cols_to_impute] = imputer.fit_transform(self.df[cols_to_impute])
        self.df[TARGET_COL] = self.df[TARGET_COL].round().astype(int).clip(1, 5)

        # Rebuild time-derived columns after reindex
        self.df["unix_ts"]     = self.df.index.astype(np.int64) // 10**9
        self.df["year"]        = self.df.index.year
        self.df["month"]       = self.df.index.month
        self.df["day"]         = self.df.index.day
        self.df["hour"]        = self.df.index.hour
        self.df["day_of_week"] = self.df.index.dayofweek
        self.df["day_of_year"] = self.df.index.dayofyear

        self.df.reset_index(inplace=True)
        log.info("  Final shape after reindex + impute: %s", self.df.shape)
        return self

    # ------------------------------------------------------------------
    # 3. Feature Engineering
    # ------------------------------------------------------------------
    def engineer_features(self) -> "AQIPreprocessor":
        log.info("Engineering features …")
        df = self.df.copy()

        # ---- Cyclical encoding of time variables ----
        df["hour_sin"]         = np.sin(2 * np.pi * df["hour"]        / 24)
        df["hour_cos"]         = np.cos(2 * np.pi * df["hour"]        / 24)
        df["dow_sin"]          = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"]          = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month_sin"]        = np.sin(2 * np.pi * df["month"]       / 12)
        df["month_cos"]        = np.cos(2 * np.pi * df["month"]       / 12)
        df["doy_sin"]          = np.sin(2 * np.pi * df["day_of_year"] / 365)
        df["doy_cos"]          = np.cos(2 * np.pi * df["day_of_year"] / 365)

        # ---- Rolling statistics for each pollutant & AQI ----
        for col in POLLUTANTS + [TARGET_COL]:
            for w in ROLLING_WINDOWS:
                df[f"{col}_roll_mean_{w}h"] = (
                    df[col].rolling(window=w, min_periods=1).mean()
                )
                df[f"{col}_roll_std_{w}h"] = (
                    df[col].rolling(window=w, min_periods=1).std().fillna(0)
                )

        # ---- Lag features for AQI ----
        for lag in LAG_HOURS:
            df[f"aqi_lag_{lag}h"] = df[TARGET_COL].shift(lag)

        # ---- AQI momentum / diff features ----
        df["aqi_diff_1h"]  = df[TARGET_COL].diff(1)
        df["aqi_diff_24h"] = df[TARGET_COL].diff(24)

        # ---- PM2.5 / PM10 ratio (fine-to-coarse particle ratio) ----
        df["pm_ratio"] = df["pm2_5"] / (df["pm10"] + 1e-6)

        # ---- NOx combined ----
        df["nox"] = df["no"] + df["no2"]

        # ---- Time-of-day categorical: rush hour, night, day ----
        df["is_rush_hour"]  = ((df["hour"].between(7, 10)) | (df["hour"].between(17, 20))).astype(int)
        df["is_night"]      = (df["hour"].between(22, 24) | df["hour"].between(0, 5)).astype(int)
        df["is_weekend"]    = (df["day_of_week"] >= 5).astype(int)

        # ---- Drop rows with NaN introduced by lags ----
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)

        self.df = df
        log.info("  Shape after feature engineering: %s", df.shape)
        return self

    # ------------------------------------------------------------------
    # 4. Scale
    # ------------------------------------------------------------------
    def scale(self) -> "AQIPreprocessor":
        log.info("Fitting scalers …")

        # All feature columns = everything except metadata + target
        exclude = {"timestamp", "unix_ts", "aqi_category",
                   "year", "month", "day", "hour", "day_of_week", "day_of_year",
                   TARGET_COL}
        self.feature_cols = [c for c in self.df.columns if c not in exclude]

        # Fit only on training portion
        n = len(self.df)
        train_end = int(n * TRAIN_RATIO)

        X_train = self.df[self.feature_cols].iloc[:train_end].values
        y_train = self.df[[TARGET_COL]].iloc[:train_end].values

        self.scaler_X.fit(X_train)
        self.scaler_y.fit(y_train)

        # Transform entire dataset (scaling stored separately — not merged into df)
        self.df["aqi_scaled"] = self.scaler_y.transform(
            self.df[[TARGET_COL]].values
        )

        log.info("  Feature count: %d", len(self.feature_cols))
        return self

    # ------------------------------------------------------------------
    # 5. Compute split indices
    # ------------------------------------------------------------------
    def compute_splits(self) -> dict:
        n = len(self.df)
        train_end = int(n * TRAIN_RATIO)
        val_end   = int(n * (TRAIN_RATIO + VAL_RATIO))
        splits = {
            "train": [0,          train_end],
            "val":   [train_end,  val_end],
            "test":  [val_end,    n],
            "total": n,
        }
        log.info("  Split sizes  — train:%d  val:%d  test:%d",
                 train_end, val_end - train_end, n - val_end)
        return splits

    # ------------------------------------------------------------------
    # 6. Save artefacts
    # ------------------------------------------------------------------
    def save(self) -> "AQIPreprocessor":
        log.info("Saving processed artefacts to: %s", self.output_dir)

        # Processed CSV
        csv_path = self.output_dir / "aqi_processed.csv"
        self.df.to_csv(csv_path, index=False)
        log.info("  Saved: %s", csv_path)

        # Scalers
        with open(self.output_dir / "scaler_features.pkl", "wb") as f:
            pickle.dump(self.scaler_X, f)
        with open(self.output_dir / "scaler_aqi.pkl", "wb") as f:
            pickle.dump(self.scaler_y, f)

        # Feature names
        with open(self.output_dir / "feature_names.json", "w") as f:
            json.dump(self.feature_cols, f, indent=2)

        # Split indices
        splits = self.compute_splits()
        with open(self.output_dir / "split_indices.json", "w") as f:
            json.dump(splits, f, indent=2)

        log.info("  All artefacts saved successfully.")
        return self

    # ------------------------------------------------------------------
    # Convenience: run full pipeline
    # ------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        return (
            self
            .load()
            .clean()
            .engineer_features()
            .scale()
            .save()
            .df
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess AQI CSV for modelling.")
    parser.add_argument("--input_csv",  required=True, help="Path to raw CSV from collect_data.py")
    parser.add_argument("--output_dir", default="data/processed", help="Where to save artefacts")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocessor = AQIPreprocessor(args.input_csv, args.output_dir)
    df = preprocessor.run()
    print("\n--- Sample (last 5 rows) ---")
    print(df.tail(5).to_string())
    print(f"\nTotal features : {len(preprocessor.feature_cols)}")
    print(f"Target column  : {TARGET_COL}")
