"""
==============================================================================
AQI Time-Series — PyTorch Dataset & DataLoader Factory
==============================================================================
Author  : Deep Learning Research Team

Design:
  AQISequenceDataset  — sliding-window dataset; yields (X_seq, y_next)
      X_seq : (seq_len, n_features)  — past `seq_len` hours of features
      y_next: (forecast_horizon,)    — next `forecast_horizon` AQI values

  build_dataloaders() — returns train/val/test DataLoaders with proper
                        split, shuffle (train only), pin_memory, num_workers.
==============================================================================
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AQISequenceDataset(Dataset):
    """
    Sliding-window time-series dataset for AQI forecasting.

    Parameters
    ----------
    features : np.ndarray  shape (N, F)  — scaled feature matrix
    targets  : np.ndarray  shape (N,)    — scaled AQI values
    seq_len  : int   — look-back window (e.g., 72 hours)
    horizon  : int   — how many steps ahead to predict (e.g., 24 hours)
    stride   : int   — step between consecutive windows (default 1)
    """

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        seq_len: int = 72,
        horizon: int = 24,
        stride: int = 1,
    ):
        super().__init__()
        assert len(features) == len(targets), "features and targets must have same length"
        assert seq_len > 0 and horizon > 0

        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets  = torch.tensor(targets,  dtype=torch.float32)
        self.seq_len  = seq_len
        self.horizon  = horizon
        self.stride   = stride

        # Pre-compute valid start indices
        max_start = len(features) - seq_len - horizon + 1
        self.indices = list(range(0, max_start, stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.indices[idx]
        end   = start + self.seq_len

        x = self.features[start:end]                   # (seq_len, F)
        y = self.targets[end : end + self.horizon]      # (horizon,)
        return x, y

    @property
    def n_features(self) -> int:
        return self.features.shape[1]

    @property
    def n_targets(self) -> int:
        return self.horizon


# ---------------------------------------------------------------------------
# Live / inference dataset (no labels)
# ---------------------------------------------------------------------------

class AQIInferenceDataset(Dataset):
    """
    Wraps the most recent `seq_len` timesteps for real-time inference.
    Accepts either a numpy array or a list of dicts (from sensor readings).
    """

    def __init__(self, feature_window: np.ndarray):
        """
        Parameters
        ----------
        feature_window : np.ndarray  shape (seq_len, n_features)
            The most recent hours of scaled sensor + weather features.
        """
        super().__init__()
        self.x = torch.tensor(feature_window, dtype=torch.float32).unsqueeze(0)  # (1, T, F)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.x[idx]


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

class AQIDataModule:
    """
    Convenience class that loads processed artefacts and builds all
    three DataLoaders in one call.

    Usage:
        dm = AQIDataModule("data/processed")
        dm.setup(seq_len=72, horizon=24)
        train_loader = dm.train_dataloader()
        val_loader   = dm.val_dataloader()
        test_loader  = dm.test_dataloader()
    """

    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self._load_artefacts()

    def _load_artefacts(self):
        log.info("Loading processed artefacts from: %s", self.processed_dir)

        csv_path = self.processed_dir / "aqi_processed.csv"
        self.df = pd.read_csv(csv_path)

        with open(self.processed_dir / "feature_names.json") as f:
            self.feature_cols = json.load(f)

        with open(self.processed_dir / "scaler_features.pkl", "rb") as f:
            self.scaler_X = pickle.load(f)

        with open(self.processed_dir / "scaler_aqi.pkl", "rb") as f:
            self.scaler_y = pickle.load(f)

        with open(self.processed_dir / "split_indices.json") as f:
            self.splits = json.load(f)

        log.info("  Dataset rows    : %d", len(self.df))
        log.info("  Feature columns : %d", len(self.feature_cols))
        log.info("  Splits          : %s", self.splits)

    def setup(
        self,
        seq_len: int  = 72,
        horizon: int  = 24,
        stride_train: int = 1,
        stride_eval: int  = 1,
    ):
        """
        Build feature matrix, apply scalers, slice splits.
        Call this once before accessing dataloaders.
        """
        self.seq_len = seq_len
        self.horizon = horizon

        # ---- Build scaled feature matrix ----
        X_raw = self.df[self.feature_cols].values.astype(np.float32)
        X_scaled = self.scaler_X.transform(X_raw)

        # Target: use pre-scaled aqi_scaled column
        y_scaled = self.df["aqi_scaled"].values.astype(np.float32)

        # ---- Slices ----
        tr_s, tr_e = self.splits["train"]
        va_s, va_e = self.splits["val"]
        te_s, te_e = self.splits["test"]

        # Give val/test a warm-up prefix of seq_len so the first window is valid
        va_s_ext = max(0, va_s - seq_len)
        te_s_ext = max(0, te_s - seq_len)

        self.train_dataset = AQISequenceDataset(
            X_scaled[tr_s:tr_e], y_scaled[tr_s:tr_e],
            seq_len=seq_len, horizon=horizon, stride=stride_train,
        )
        self.val_dataset = AQISequenceDataset(
            X_scaled[va_s_ext:va_e], y_scaled[va_s_ext:va_e],
            seq_len=seq_len, horizon=horizon, stride=stride_eval,
        )
        self.test_dataset = AQISequenceDataset(
            X_scaled[te_s_ext:te_e], y_scaled[te_s_ext:te_e],
            seq_len=seq_len, horizon=horizon, stride=stride_eval,
        )

        log.info("Dataset sizes — train:%d  val:%d  test:%d",
                 len(self.train_dataset),
                 len(self.val_dataset),
                 len(self.test_dataset))

    def train_dataloader(
        self,
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
            persistent_workers=(num_workers > 0),
        )

    def val_dataloader(
        self,
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=(num_workers > 0),
        )

    def test_dataloader(
        self,
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=(num_workers > 0),
        )

    def get_latest_window(self, seq_len: Optional[int] = None) -> np.ndarray:
        """
        Returns the last `seq_len` scaled feature rows for live inference.
        """
        seq_len = seq_len or self.seq_len
        X_raw = self.df[self.feature_cols].values[-seq_len:].astype(np.float32)
        return self.scaler_X.transform(X_raw)

    def inverse_transform_aqi(self, scaled: np.ndarray) -> np.ndarray:
        """Inverse-transform scaled AQI predictions back to 1-5 range."""
        if scaled.ndim == 1:
            scaled = scaled.reshape(-1, 1)
        return self.scaler_y.inverse_transform(scaled).flatten()


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_dir", default="data/processed")
    parser.add_argument("--seq_len",  type=int, default=72)
    parser.add_argument("--horizon",  type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    dm = AQIDataModule(args.processed_dir)
    dm.setup(seq_len=args.seq_len, horizon=args.horizon)

    loader = dm.train_dataloader(batch_size=args.batch_size, num_workers=0)
    x_batch, y_batch = next(iter(loader))
    print(f"\nBatch X shape : {x_batch.shape}")   # (B, T, F)
    print(f"Batch y shape : {y_batch.shape}")   # (B, H)
    print(f"n_features    : {dm.train_dataset.n_features}")
    print(f"n_targets     : {dm.train_dataset.n_targets}")
