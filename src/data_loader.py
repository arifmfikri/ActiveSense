from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATASET_ROOT, INERTIAL_CHANNELS


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    return path


def load_activity_labels(dataset_root: Path = DATASET_ROOT) -> pd.DataFrame:
    path = _require_file(dataset_root / "activity_labels.txt")
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"],
        dtype={"activity_id": np.int64, "activity_name": str},
    )
    if len(df) != 6:
        raise ValueError(f"Expected 6 activity labels, got {len(df)}")
    return df


def disambiguate_feature_names(raw_names: list[str]) -> list[str]:
    counts = Counter(raw_names)
    return [
        f"{name}__idx{idx}" if counts[name] > 1 else name
        for idx, name in enumerate(raw_names, start=1)
    ]


def load_features(dataset_root: Path = DATASET_ROOT) -> pd.DataFrame:
    path = _require_file(dataset_root / "features.txt")
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["feature_idx", "raw_name"],
        dtype={"feature_idx": np.int64, "raw_name": str},
    )
    df["feature_name"] = disambiguate_feature_names(df["raw_name"].tolist())
    # Verify 1-based contiguous ordering matches UCI HAR spec.
    if not np.array_equal(df["feature_idx"].to_numpy(), np.arange(1, len(df) + 1)):
        raise ValueError("features.txt indices are not strictly contiguous 1..N")
    return df


def load_split(
    split: str,
    dataset_root: Path = DATASET_ROOT,
    feature_names: list[str] | None = None,
    activity_map: dict[int, str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series | None]:
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    split_dir = dataset_root / split
    x_path = _require_file(split_dir / f"X_{split}.txt")
    y_path = _require_file(split_dir / f"y_{split}.txt")
    subj_path = _require_file(split_dir / f"subject_{split}.txt")

    if feature_names is None:
        feature_names = load_features(dataset_root)["feature_name"].tolist()

    X = pd.read_csv(x_path, sep=r"\s+", header=None, names=feature_names, dtype=np.float64)
    y = pd.read_csv(y_path, header=None, names=["activity_id"], dtype=np.int64)["activity_id"]
    subjects = pd.read_csv(subj_path, header=None, names=["subject_id"], dtype=np.int64)["subject_id"]

    if not (len(X) == len(y) == len(subjects)):
        raise ValueError(
            f"Row mismatch in {split}: X={len(X)}, y={len(y)}, subject={len(subjects)}"
        )

    y_name = y.map(activity_map).rename("activity_name") if activity_map else None
    return X, y, subjects, y_name


def load_inertial_signals(
    split: str,
    dataset_root: Path = DATASET_ROOT,
) -> dict[str, np.ndarray]:
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    sig_dir = dataset_root / split / "Inertial Signals"
    signals: dict[str, np.ndarray] = {}
    for ch in INERTIAL_CHANNELS:
        path = _require_file(sig_dir / f"{ch}_{split}.txt")
        signals[ch] = np.loadtxt(path, dtype=np.float64)
    return signals
