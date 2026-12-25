import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

CLASS_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
DYNAMIC_IDS: tuple[int, ...] = (1, 2, 3)
STATIC_IDS: tuple[int, ...] = (4, 5, 6)
SITTING_ID: int = 4


class HierarchicalHARClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage Static vs Dynamic classifier outputting original 6-class IDs.

    Works with either 1..6 labels or 0..5 labels when stage_offset=1 is passed.
    """

    def __init__(
        self,
        stage1_estimator: BaseEstimator,
        dynamic_estimator: BaseEstimator,
        static_estimator: BaseEstimator,
        routing: str = "soft",
        zero_indexed: bool = False,
    ):
        self.stage1_estimator = stage1_estimator
        self.dynamic_estimator = dynamic_estimator
        self.static_estimator = static_estimator
        self.routing = routing
        self.zero_indexed = zero_indexed

    def _group_sets(self) -> tuple[set[int], set[int], list[int]]:
        if self.zero_indexed:
            return {0, 1, 2}, {3, 4, 5}, [0, 1, 2, 3, 4, 5]
        return set(DYNAMIC_IDS), set(STATIC_IDS), list(CLASS_IDS)

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=np.int64)
        dyn_set, sta_set, classes = self._group_sets()
        is_static = np.isin(y_arr, list(sta_set)).astype(np.int64)  # 0=Dynamic, 1=Static

        self.classes_ = np.asarray(classes, dtype=np.int64)
        self.stage1_ = clone(self.stage1_estimator).fit(X, is_static)

        dyn_mask = is_static == 0
        sta_mask = is_static == 1
        X_dyn = X.iloc[dyn_mask] if hasattr(X, "iloc") else X[dyn_mask]
        X_sta = X.iloc[sta_mask] if hasattr(X, "iloc") else X[sta_mask]
        self.stage2_dyn_ = clone(self.dynamic_estimator).fit(X_dyn, y_arr[dyn_mask])
        self.stage2_sta_ = clone(self.static_estimator).fit(X_sta, y_arr[sta_mask])
        return self

    def predict_stage1(self, X) -> np.ndarray:
        return self.stage1_.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        p_grp = self.stage1_.predict_proba(X)  # col 0=Dynamic, col 1=Static
        p_dyn = self.stage2_dyn_.predict_proba(X)
        p_sta = self.stage2_sta_.predict_proba(X)
        return np.hstack([p_grp[:, [0]] * p_dyn, p_grp[:, [1]] * p_sta])

    def predict(self, X) -> np.ndarray:
        if self.routing == "soft":
            return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        if self.routing != "hard":
            raise ValueError(f"Unsupported routing: {self.routing!r}")

        g_pred = self.stage1_.predict(X)
        out = np.empty(len(g_pred), dtype=np.int64)
        dyn_mask = g_pred == 0
        sta_mask = g_pred == 1
        if np.any(dyn_mask):
            X_dyn = X.iloc[dyn_mask] if hasattr(X, "iloc") else X[dyn_mask]
            out[dyn_mask] = self.stage2_dyn_.predict(X_dyn)
        if np.any(sta_mask):
            X_sta = X.iloc[sta_mask] if hasattr(X, "iloc") else X[sta_mask]
            out[sta_mask] = self.stage2_sta_.predict(X_sta)
        return out


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    p_cls, r_cls, f_cls, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CLASS_IDS), zero_division=0
    )
    sit_idx = CLASS_IDS.index(SITTING_ID)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sitting_precision": float(p_cls[sit_idx]),
        "sitting_recall": float(r_cls[sit_idx]),
        "sitting_f1": float(f_cls[sit_idx]),
    }


def evaluate_model_cv(
    exp_id: str,
    model_name: str,
    family: str,
    estimator_factory: Callable[[], BaseEstimator],
    X: pd.DataFrame,
    y: pd.Series,
    subjects: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    zero_indexed: bool = False,
    track_stage1: bool = False,
) -> dict:
    """Run leak-free CV on identical subject-disjoint folds and return full diagnostics."""
    y_all = y.to_numpy(dtype=np.int64)
    oof_pred = np.empty(len(y_all), dtype=np.int64)
    oof_proba = None
    fold_rows = []
    stage1_rows = []

    for fold_num, (tr_idx, va_idx) in enumerate(folds, start=1):
        assert len(set(subjects.iloc[tr_idx]) & set(subjects.iloc[va_idx])) == 0
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr_orig = y_all[tr_idx]
        y_va_orig = y_all[va_idx]
        y_tr = y_tr_orig - 1 if zero_indexed else y_tr_orig

        est = estimator_factory()
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred_raw = est.predict(X_va)
        infer_time = time.perf_counter() - t1

        pred_orig = np.asarray(pred_raw, dtype=np.int64) + (1 if zero_indexed else 0)
        oof_pred[va_idx] = pred_orig

        if hasattr(est, "predict_proba"):
            # Hard VotingClassifier intentionally has no predict_proba.
            try:
                proba = est.predict_proba(X_va)
                if oof_proba is None:
                    oof_proba = np.zeros((len(y_all), len(CLASS_IDS)), dtype=np.float64)
                oof_proba[va_idx] = proba
            except AttributeError:
                oof_proba = None

        if track_stage1:
            g_true = np.isin(y_va_orig, list(STATIC_IDS)).astype(np.int64)
            g_pred = est.predict_stage1(X_va)
            stage1_rows.append(
                {
                    "exp_id": exp_id,
                    "model": model_name,
                    "fold": fold_num,
                    "stage1_accuracy": float(accuracy_score(g_true, g_pred)),
                    "stage1_f1_macro": float(f1_score(g_true, g_pred, average="macro")),
                    "stage1_errors": int((g_true != g_pred).sum()),
                    "sitting_misrouted_to_dynamic": int(((y_va_orig == SITTING_ID) & (g_pred == 0)).sum()),
                }
            )

        metrics = _compute_metrics(y_va_orig, pred_orig)
        fold_rows.append(
            {
                "exp_id": exp_id,
                "model": model_name,
                "family": family,
                "fold": fold_num,
                "n_val_rows": int(len(va_idx)),
                "train_time_sec": float(train_time),
                "infer_time_sec": float(infer_time),
                "infer_ms_per_sample": float(1000.0 * infer_time / len(va_idx)),
                **metrics,
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    oof_metrics = _compute_metrics(y_all, oof_pred)
    cm = confusion_matrix(y_all, oof_pred, labels=list(CLASS_IDS))

    summary = {
        "exp_id": exp_id,
        "model": model_name,
        "family": family,
        "zero_indexed_labels": zero_indexed,
        "accuracy_mean": float(fold_df["accuracy"].mean()),
        "accuracy_std": float(fold_df["accuracy"].std(ddof=1)),
        "macro_precision_mean": float(fold_df["macro_precision"].mean()),
        "macro_precision_std": float(fold_df["macro_precision"].std(ddof=1)),
        "macro_recall_mean": float(fold_df["macro_recall"].mean()),
        "macro_recall_std": float(fold_df["macro_recall"].std(ddof=1)),
        "macro_f1_mean": float(fold_df["macro_f1"].mean()),
        "macro_f1_std": float(fold_df["macro_f1"].std(ddof=1)),
        "weighted_f1_mean": float(fold_df["weighted_f1"].mean()),
        "weighted_f1_std": float(fold_df["weighted_f1"].std(ddof=1)),
        "balanced_accuracy_mean": float(fold_df["balanced_accuracy"].mean()),
        "balanced_accuracy_std": float(fold_df["balanced_accuracy"].std(ddof=1)),
        "sitting_precision_mean": float(fold_df["sitting_precision"].mean()),
        "sitting_precision_std": float(fold_df["sitting_precision"].std(ddof=1)),
        "sitting_recall_mean": float(fold_df["sitting_recall"].mean()),
        "sitting_recall_std": float(fold_df["sitting_recall"].std(ddof=1)),
        "sitting_f1_mean": float(fold_df["sitting_f1"].mean()),
        "sitting_f1_std": float(fold_df["sitting_f1"].std(ddof=1)),
        "train_time_total_sec": float(fold_df["train_time_sec"].sum()),
        "train_time_fold_mean_sec": float(fold_df["train_time_sec"].mean()),
        "infer_time_total_sec": float(fold_df["infer_time_sec"].sum()),
        "infer_ms_per_sample_mean": float(fold_df["infer_ms_per_sample"].mean()),
        "oof_macro_f1": oof_metrics["macro_f1"],
        "oof_accuracy": oof_metrics["accuracy"],
        "oof_balanced_accuracy": oof_metrics["balanced_accuracy"],
        "oof_sitting_recall": oof_metrics["sitting_recall"],
        "sit_to_stand_oof": int(cm[3, 4]),
        "stand_to_sit_oof": int(cm[4, 3]),
        "sit_to_lay_oof": int(cm[3, 5]),
    }

    return {
        "summary": summary,
        "fold_df": fold_df,
        "stage1_rows": stage1_rows,
        "oof_pred": oof_pred,
        "oof_proba": oof_proba,
        "confusion_matrix": cm,
    }


class ZeroIndexedWrapper(ClassifierMixin, BaseEstimator):
    """Wrap estimators requiring 0..K-1 labels (e.g., XGBoost) to expose original labels."""

    def __init__(self, estimator: BaseEstimator):
        self.estimator = estimator

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_ = np.sort(np.unique(y_arr))
        self._class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_enc = np.array([self._class_to_idx[c] for c in y_arr], dtype=np.int64)
        self.estimator_ = clone(self.estimator).fit(X, y_enc)
        return self

    def predict(self, X) -> np.ndarray:
        idx = np.asarray(self.estimator_.predict(X), dtype=np.int64)
        return self.classes_[idx]

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator_.predict_proba(X)


class LayingSpecializedStaticClassifier(ClassifierMixin, BaseEstimator):
    """Two-step static classifier: tree/booster isolates LAYING (6), linear/SVM splits SIT (4) vs STD (5)."""

    def __init__(self, laying_estimator: BaseEstimator, sit_stand_estimator: BaseEstimator):
        self.laying_estimator = laying_estimator
        self.sit_stand_estimator = sit_stand_estimator

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([4, 5, 6], dtype=np.int64)
        is_laying = (y_arr == 6).astype(np.int64)
        self.laying_clf_ = clone(self.laying_estimator).fit(X, is_laying)

        upright_mask = is_laying == 0
        X_up = X.iloc[upright_mask] if hasattr(X, "iloc") else X[upright_mask]
        y_up = (y_arr[upright_mask] == 5).astype(np.int64)  # 0=SITTING(4), 1=STANDING(5)
        self.sit_stand_clf_ = clone(self.sit_stand_estimator).fit(X_up, y_up)
        return self

    def predict_proba(self, X) -> np.ndarray:
        p_lay = self.laying_clf_.predict_proba(X)  # col 0=upright, col 1=LAYING
        p_ss = self.sit_stand_clf_.predict_proba(X)  # col 0=SIT(4), col 1=STD(5)
        return np.hstack([p_lay[:, [0]] * p_ss, p_lay[:, [1]]])

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
