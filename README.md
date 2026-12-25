# 📱 ActiveSense

ActiveSense is a smartphone physical activity classification system based on inertial sensors (accelerometer and gyroscope), integrated with a sitting-duration monitor and activity reminder trigger module. Classification runs on time-window features under subject-disjoint validation, and its outputs feed a separate state machine that filters brief false positives and tracks sitting duration without double-counting overlap. This repository contains the experiment pipeline, verified model artifacts, reminder unit tests, and full research documentation.

## 📖 Project Description

This project uses the public **UCI HAR v1.0** dataset covering 30 subjects across 6 activities (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`), with 561 sensor features extracted from `2.56 s` sliding windows (128 samples at `50 Hz`) with `50%` overlap. The system strictly separates the stateless activity classification layer from the stateful sitting-reminder state machine, using an effective stride of `1.28 s` to prevent double-counting overlapping windows. The `45-minute` (`2,700 s`) sitting threshold is an engineering simulation parameter rather than a medical claim or recommendation; this version stops at official test set evaluation and reminder logic validation, and does not include mobile app deployment or real-time on-device testing.

## ✨ Key Features

- Subject-leak-free modeling pipeline using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, with `X_test` locked until single-shot final evaluation.
- Systematic comparison of 6 pre-registered candidates across paradigms: *Soft Voting Ensemble* (`ENS-SV-4M`), *Hybrid Hierarchical 2-Stage* (`HYB-XGBLAY-LR`), calibrated linear and RBF `SVC` (`TUN-SVC`, `TUN-SVC-RBF`), `RFE-100` feature selection (`TC-RFE100-LR`), and a `LogisticRegression` baseline (`EXP-A03`).
- Targeted handling of static-class confusion (`SITTING` vs `STANDING`) and elimination of `LAYING -> STANDING` errors through the complementarity of linear/margin models and tree/boosting models.
- Decoupled reminder module ([src/reminder.py](src/reminder.py)) with temporal smoothing (`3/5`), `1.28 s` stride-based duration accumulation, grace period reset (`60 s`), cooldown (`600 s`), and missing-prediction handling (pause on gaps `> 5 s`, reset on gaps `> 300 s`).
- Full reproducibility spanning 9 executed notebooks with zero errors, an automated unit test suite, SHA-256 metadata for all model artifacts, and complete research reports.

## 📁 Folder Structure

```text
ActiveSense/
├── dataset/
│   └── UCI_HAR/          # 28 core UCI HAR v1.0 files (train/, test/, Inertial Signals/)
├── papers/               # Local reference PDFs (excluded from Git; see citations below)
├── notebooks/            # 9 experiment notebooks (01 through 08, including 04b)
├── src/                  # 6 modules: config, data_loader, preprocessing, validation, modeling, reminder
├── outputs/
│   ├── experiments/      # 5 OOF/test prediction and experiment config JSON/CSV files
│   ├── figures/          # 25 EDA, CV, tuning, final evaluation, and interpretability plots
│   ├── models/           # 6 model artifacts, final_model.joblib, model_metadata.json, RFE feature list
│   └── tables/           # 53 metric, per-subject score, statistics, and diagnostic CSV tables
├── reports/              # 20 core research and per-stage report documents
├── tests/                # 1 unit test suite: test_reminder.py (10 synthetic scenarios)
├── .gitignore
├── README.md
└── requirements.txt
```

Detailed methodology, dataset audits, and stage-by-stage results live in `reports/`, with the [Full Research Report](reports/FINAL_RESEARCH_REPORT.md) serving as the main synthesis document. Note that repository reports in `reports/` are written in Indonesian. Literature comparisons cite Anguita et al. (2013, *ESANN 2013*, pp. 437-442, ISBN `978-2-87419-081-0`), Minarno et al. (2021, *TELKOMNIKA* 19(6), 1857-1864, DOI `10.12928/TELKOMNIKA.v19i6.20994`), and Prathama et al. (2026, *Jurnal RESTI* 10(2), 289-297, DOI `10.29207/resti.v10i2.6936`); the third-party PDFs are excluded from version control via `.gitignore`.

## 🛠️ Requirements

| Tool / Library | Version |
| --- | --- |
| Python | `3.15.3` (64-bit, Windows) |
| NumPy & Pandas | `2.5.5` / `3.1.2` |
| SciPy & Joblib | `1.18.1` / `1.6.0` |
| scikit-learn | `1.10.0` |
| XGBoost & LightGBM | `3.5.0` / `4.7.0` |
| Optuna | `5.1.0` |
| Matplotlib & Seaborn | `3.11.2` / `0.13.2` |

`PyTorch` and `CatBoost` are intentionally omitted from [requirements.txt](requirements.txt) because the `1D-CNN` experiment is deferred and `CatBoost` does not provide a `cp315` wheel.

## 🚀 Running Locally

Run all commands below from the `ActiveSense/` repository root.

### 1. Set up the Python environment and dependencies

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Verify data loading and final model inference

```bash
python -c "import joblib; from src.data_loader import load_split; X_test, y_test, subj, _ = load_split('test'); m = joblib.load('outputs/models/final_model.joblib'); p = m.predict(X_test.iloc[:5]); print(X_test.shape, len(subj.unique()), p.tolist())"
```

### 3. Run reminder unit tests and explore the experiment notebooks

```bash
python -m unittest discover -s tests -v
jupyter lab notebooks/
```

The notebooks run sequentially from `notebooks/01_data_loading.ipynb`, `02_eda.ipynb`, `03_preprocessing.ipynb`, `04_feature_engineering.ipynb`, `04b_augmentation_feasibility.ipynb`, `05_baseline_benchmarking.ipynb`, `06_hyperparameter_tuning.ipynb`, `07_final_training.ipynb`, through `08_final_evaluation.ipynb`.

## 📊 Evaluation & Comparison Summary

**Primary Model (`ENS-SV-4M`).** On the UCI HAR official test set (`n = 2,947`, `9` disjoint subjects: `[2, 4, 9, 10, 12, 13, 18, 20, 24]`), `ENS-SV-4M` (`SoftVote(LR+SVC+ET+XGB)`, `561` features, stored bit-identically at `outputs/models/final_model.joblib`) achieves `96.54%` Accuracy (`2,845/2,947`), `96.52%` Macro F1, `0.9584` Cohen's Kappa, `0.9989` Macro ROC-AUC, and `94.35 ± 3.72%` CV Macro F1 (`Δ Test−CV = +2.17 pp`). On the critical `SITTING` class (`n = 491`), it reaches `97.12%` Precision, `89.41%` Recall, and `93.11%` F1 (`FP = 13`, `FN = 52`), while reducing `LAYING -> STANDING` errors to `0` (`LAYING` F1 `0.9991`, recall `537/537`). Artifact size is `14.64 MB` with `0.270 ms/window` inference latency (`0.021%` of the `1,280 ms` stride, measured on a laptop CPU excluding the cost of extracting the 561 FFT/filter features).

**Lightweight Alternatives & Efficiency Trade-offs.** The 2-stage hybrid `HYB-XGBLAY-LR` (`0.11 MB`, `0.046 ms/window`) reaches `96.17%` Macro F1, `96.17%` Accuracy, `88.59%` `SITTING` Recall, `1.0000` `LAYING` F1, and `0` `LAYING -> STANDING` errors, making it `134×` smaller and `5.9×` faster than `ENS-SV-4M` at a `0.35 pp` Macro F1 cost. The reduced-feature candidate `TC-RFE100-LR` (`100` features, `0.03 MB`, `0.007 ms/window`) achieves `95.57%` Macro F1 (`86.97%` `SITTING` Recall, `0` `LAYING -> STANDING` errors) and still outperforms the baseline anchor `EXP-A03` (`561` features, `0.05 MB`, `0.012 ms/window`, `95.46%` Macro F1, `95.49%` Accuracy, `4` `LAYING -> STANDING` errors all in `subject 10`). For additional `561`-feature reference, `TUN-SVC` (linear) achieves `96.15%` Macro F1 (`3.60 MB`, `0.141 ms/window`) and `TUN-SVC-RBF` achieves `94.92%` Macro F1 (`6.41 MB`, `0.669 ms/window`).

**Literature Comparison & Caveats.** On the same UCI HAR official test set, Anguita et al. (2013) report `96%` (Table 4 recomputation: `96.37%` Accuracy or `2,840/2,947`, `87.98%` `SITTING` Recall or `432/491`), placing `ENS-SV-4M` ahead by `+0.17 pp` Accuracy and `+1.43 pp` `SITTING` Recall. Minarno et al. (2021) train a 1D-CNN on raw `128×9` signals (Table 5: `97.01%`), but the paper leaves `"validation data"` (`2,947` samples) ambiguous, lists mismatched sample counts in `Table 2` (`7,415/2,996`), and shows likely row-column transposition in Table 5, preventing a direct apples-to-apples comparison. Prathama et al. (2026) evaluate the **HARTH v2.0** free-living dataset (31 subjects, 15 classes, dual AX3 accelerometers without a gyroscope) using an `80:10:10` stratified split performed after `50%` window overlap, so its protocol and numbers are not directly comparable to UCI HAR.

[Research Report](reports/FINAL_RESEARCH_REPORT.md) · [Final Evaluation Report](reports/FINAL_EVALUATION_REPORT.md) · [Literature Review](reports/LITERATURE_REVIEW.md) · [EDA Report](reports/EDA_REPORT.md)

## 🧪 Testing

```bash
python -m unittest discover -s tests -v
python -c "import src.config, src.data_loader; print(src.config.DATASET_ROOT.exists())"
python -c "import hashlib, pathlib, joblib; p = pathlib.Path('outputs/models/final_model.joblib'); print(hashlib.sha256(p.read_bytes()).hexdigest()); m = joblib.load(p); print(type(m).__name__)"
```

- `tests/test_reminder.py` passes `10/10` synthetic scenarios (`0.022 s`), covering continuous accumulation, `WALKING`/`LAYING` transitions, `60 s` `STANDING` grace period, `3/5` smoothing, exact `>= 2,700 s` triggering, `600 s` cooldown, missing gaps (`> 5 s` pause, `> 300 s` reset), `1.28 s` anti-double-counting, and the optional confidence gate.
- All 9 notebooks (`01` through `08`, including `04b`) have all code cells executed with `0` errors.
- Anti-leakage checks pass: `0` subject overlap between train (`21` subjects) and test (`9` subjects) or across CV folds, `subject_id` excluded from `X`, and `final_model.joblib` is bit-identical to `champion_ens_sv_4m.joblib` (SHA-256 `044ad65ac47cb539efa03bb8ea736ad5ab9d433f59a457908ec9ef5cc961dde2`).
- All 6 model artifacts record `reload_smoke_ok: true` in [outputs/models/model_metadata.json](outputs/models/model_metadata.json); importing `src.data_loader` and running `joblib.load` requires installing `requirements.txt` in `.venv`.
- Testing does not yet cover mobile deployment, battery/thermal profiling, on-device FFT/filter feature extraction, or real-world 45-minute free-living validation.

## 🎬 Simulation & Evaluation Trace

A read-only end-to-end trace ran on `subject 24` (official test set) by streaming `ENS-SV-4M` predictions into `SittingReminder` ([outputs/tables/reminder_test_trace_summary.csv](outputs/tables/reminder_test_trace_summary.csv)). Across `381` windows (`486.4 s` simulated span), the trace recorded `68` actual, `68` predicted, and `68` smoothed `SITTING` windows, with a maximum accumulated sitting duration of `43.52 s` (`34 × 1.28 s`), `0` triggers at the 45-minute threshold, and final state `IDLE_ACTIVE`. This confirms consistent inference-to-state-machine flow on a short lab session rather than validating 45-minute continuous sitting detection in real-world conditions.

[Confusion Matrix](outputs/figures/final_confusion_matrix.png) · [Model Comparison](outputs/figures/model_comparison.png) · [Feature Interpretability](outputs/figures/final_interpretability.png)
