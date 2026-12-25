from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import DATASET_ROOT, INERTIAL_CHANNELS
from src.data_loader import load_inertial_signals


class CorrelationPruner(BaseEstimator, TransformerMixin):
    """Drop features whose absolute Pearson correlation exceeds threshold on training data."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.n_features_in_ = df.shape[1]
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)

        corr = df.corr(method="pearson").abs().to_numpy()
        upper = np.triu(corr, k=1)
        # Drop the later column whenever a pair exceeds threshold.
        to_drop_idx = {
            j for j in range(upper.shape[1]) if np.any(upper[:j, j] >= self.threshold)
        }
        self.keep_mask_ = np.array(
            [i not in to_drop_idx for i in range(self.n_features_in_)], dtype=bool
        )
        self.dropped_features_ = self.feature_names_in_[~self.keep_mask_].tolist()
        self.kept_features_ = self.feature_names_in_[self.keep_mask_].tolist()
        return self

    def transform(self, X):
        check_is_fitted(self, ["keep_mask_", "n_features_in_"])
        if isinstance(X, pd.DataFrame):
            if X.shape[1] != self.n_features_in_:
                raise ValueError(f"Expected {self.n_features_in_} columns, got {X.shape[1]}")
            return X.iloc[:, self.keep_mask_].copy()
        arr = np.asarray(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} columns, got {arr.shape[1]}")
        return arr[:, self.keep_mask_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, ["kept_features_"])
        return np.asarray(self.kept_features_, dtype=object)


class RawSignalStandardizer(BaseEstimator, TransformerMixin):
    """Fit per-channel Z-score statistics on training tensor shaped (N, timesteps, channels)."""

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array (N, timesteps, channels), got shape {arr.shape}")
        self.n_channels_ = arr.shape[2]
        self.mean_ = arr.mean(axis=(0, 1), keepdims=True)
        self.std_ = arr.std(axis=(0, 1), keepdims=True)
        self.std_ = np.where(self.std_ == 0.0, 1.0, self.std_)
        return self

    def transform(self, X):
        check_is_fitted(self, ["mean_", "std_", "n_channels_"])
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[2] != self.n_channels_:
            raise ValueError(f"Expected shape (N, T, {self.n_channels_}), got {arr.shape}")
        return (arr - self.mean_) / self.std_


def build_scaled_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """StandardScaler wrapped in ColumnTransformer for LR, KNN, and SVM."""
    ct = ColumnTransformer(
        transformers=[("scale", StandardScaler(), feature_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


def build_unscaled_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Passthrough ColumnTransformer for tree ensembles (RF, ExtraTrees)."""
    ct = ColumnTransformer(
        transformers=[("passthrough", "passthrough", feature_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


def build_xgb_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Passthrough numeric ColumnTransformer ready for XGBoost without unnecessary scaling."""
    # XGBoost is intentionally deferred; keep builder pure scikit-learn.
    ct = ColumnTransformer(
        transformers=[("numeric", "passthrough", feature_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


def build_pca_preprocessor(
    feature_cols: list[str],
    n_components: int | float = 0.95,
    random_state: int = 42,
) -> Pipeline:
    """StandardScaler -> PCA pipeline (fit strictly on training fold)."""
    pipe = Pipeline(
        steps=[
            ("scaler", build_scaled_preprocessor(feature_cols)),
            ("pca", PCA(n_components=n_components, random_state=random_state)),
        ]
    )
    return pipe


def load_raw_inertial_tensor(
    split: str,
    dataset_root: Path = DATASET_ROOT,
    dtype=np.float64,
) -> np.ndarray:
    """Stack the 9 UCI HAR Inertial Signals into (samples, 128, 9) channels-last tensor."""
    signals = load_inertial_signals(split, dataset_root=dataset_root)
    stacked = np.stack([signals[ch] for ch in INERTIAL_CHANNELS], axis=-1).astype(dtype)
    if stacked.ndim != 3 or stacked.shape[1] != 128 or stacked.shape[2] != 9:
        raise ValueError(f"Unexpected raw tensor shape for {split}: {stacked.shape}")
    return stacked


def build_raw_signal_pipeline() -> Pipeline:
    """Separate preprocessing pipeline for raw inertial signals (samples, 128, 9)."""
    return Pipeline(steps=[("channel_scaler", RawSignalStandardizer())])
