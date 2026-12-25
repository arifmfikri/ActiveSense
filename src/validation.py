import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.config import RANDOM_SEED


def get_subject_cv_splitter(
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = RANDOM_SEED,
) -> StratifiedGroupKFold:
    """Return reproducible subject-grouped stratified CV splitter."""
    return StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )


def get_group_kfold_splitter(n_splits: int = 5) -> GroupKFold:
    return GroupKFold(n_splits=n_splits)


def verify_no_subject_leakage(
    X_columns: list[str],
    train_subjects: pd.Series,
    test_subjects: pd.Series,
    y_train: pd.Series,
    splitter,
    expected_classes: set[int] | None = None,
) -> dict:
    """Run automated assertions guaranteeing zero subject leakage."""
    if expected_classes is None:
        expected_classes = set(range(1, 7))

    assert "subject_id" not in X_columns, "subject_id must never be a predictive feature!"

    tr_subj_set = set(train_subjects.unique().tolist())
    te_subj_set = set(test_subjects.unique().tolist())
    assert len(tr_subj_set & te_subj_set) == 0, (
        f"Train/Test subject overlap: {sorted(tr_subj_set & te_subj_set)}"
    )

    seen_val_subjects: list[int] = []
    fold_checks = []
    for fold, (tr_idx, va_idx) in enumerate(
        splitter.split(np.zeros((len(y_train), 1)), y_train, groups=train_subjects),
        start=1,
    ):
        f_tr_subj = set(train_subjects.iloc[tr_idx].unique().tolist())
        f_va_subj = set(train_subjects.iloc[va_idx].unique().tolist())
        overlap = f_tr_subj & f_va_subj
        assert len(overlap) == 0, f"Fold {fold} train/val subject overlap: {sorted(overlap)}"
        assert set(y_train.iloc[va_idx].unique().tolist()) == expected_classes, (
            f"Fold {fold} validation missing classes!"
        )
        seen_val_subjects.extend(sorted(f_va_subj))
        fold_checks.append(
            {
                "fold": fold,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "n_train_subjects": int(len(f_tr_subj)),
                "n_val_subjects": int(len(f_va_subj)),
                "subject_overlap": int(len(overlap)),
            }
        )

    assert sorted(seen_val_subjects) == sorted(tr_subj_set), (
        "Each training subject must appear in validation exactly once!"
    )
    return {
        "train_test_subject_overlap": 0,
        "subject_id_in_features": False,
        "n_folds_verified": len(fold_checks),
        "all_val_subjects_disjoint": True,
        "each_subject_validated_once": True,
        "fold_checks": fold_checks,
    }


def summarize_cv_splits(
    y: pd.Series,
    groups: pd.Series,
    splitter,
    activity_map: dict[int, str],
) -> pd.DataFrame:
    rows = []
    ordered_acts = [activity_map[i] for i in sorted(activity_map)]
    y_names = y.map(activity_map)
    for fold, (_, va_idx) in enumerate(
        splitter.split(np.zeros((len(y), 1)), y, groups=groups), start=1
    ):
        va_subj = sorted(groups.iloc[va_idx].unique().tolist())
        vc = y_names.iloc[va_idx].value_counts()
        row = {
            "fold": fold,
            "n_val_subjects": len(va_subj),
            "val_subjects": str(va_subj),
            "n_val_rows": len(va_idx),
        }
        for act in ordered_acts:
            row[act] = int(vc.get(act, 0))
            row[f"{act}_pct"] = round(100.0 * vc.get(act, 0) / len(va_idx), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def verify_scaler_fitted_on_train_only(
    fitted_ct,
    X_train_fold: pd.DataFrame,
    X_val_fold: pd.DataFrame,
    atol: float = 1e-10,
) -> dict:
    """Assert fitted StandardScaler stats match X_train_fold exclusively (not train+val)."""
    scaler = fitted_ct.named_transformers_["scale"]
    tr_mean = X_train_fold.mean(axis=0).to_numpy()
    comb_mean = pd.concat([X_train_fold, X_val_fold], axis=0).mean(axis=0).to_numpy()

    matches_train = bool(np.allclose(scaler.mean_, tr_mean, atol=atol))
    matches_combined = bool(np.allclose(scaler.mean_, comb_mean, atol=1e-6))
    assert matches_train, "Scaler mean does not match training fold!"
    assert not matches_combined, "Scaler mean unexpectedly matches train+val combined!"
    return {
        "matches_train_fold_exact": matches_train,
        "matches_combined_train_val": matches_combined,
        "max_abs_diff_vs_train": float(np.max(np.abs(scaler.mean_ - tr_mean))),
        "max_abs_diff_vs_combined": float(np.max(np.abs(scaler.mean_ - comb_mean))),
    }
