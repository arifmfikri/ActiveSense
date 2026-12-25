# EXPERIMENT_MATRIX.md — Matriks Eksperimen Terkontrol (Tracks A–E)

**Tahap:** Tahap 5 — Algorithm Research and Model Selection  
**Tanggal:** 25 Desember 2026  
**Protokol Bersama:** `train` UCI HAR v1.0 (`7.352 × 561`, `21` subjek), **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`**, **tanpa ROS/SMOTE**, **`RANDOM_SEED = 42`**, **`X_test`/`y_test`/`subject_test` TERKUNCI hingga Tahap 8**.

---

## 1. Tahap 6 — Baseline Benchmarking (8 Model Default, 561 Fitur)

| Exp ID | Track | Tier | Model | Preprocessor (`src/preprocessing.py`) | Label Encoding | Status Dependency | Catatan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `EXP-A01` | A | Baseline | `DummyClassifier(most_frequent)` | `unscaled` | `1..6` | Siap | Batas bawah kewarasan |
| `EXP-A02` | A | Baseline | `DecisionTreeClassifier` | `unscaled` | `1..6` | Siap | Pohon tunggal interpretatif |
| `EXP-A03` | A | Main | `LogisticRegression(max_iter=1000)` | `scaled` (`StandardScaler`) | `1..6` | Siap | Referensi linear kuat (`93,48%` di 3.5) |
| `EXP-A04` | A | Main | `KNeighborsClassifier(n_neighbors=5)` | `scaled` | `1..6` | Siap | Pembanding berbasis jarak |
| `EXP-A05` | A | Main | `SVC(kernel='rbf', probability=True)` | `scaled` | `1..6` | Siap | Keluarga benchmark Anguita et al. (2013) |
| `EXP-A06` | A | Main | `RandomForestClassifier(n_estimators=200)` | `unscaled` | `1..6` | Siap | Ensemble bagging (`90,21%` di 3.5) |
| `EXP-A07` | A | Main | `ExtraTreesClassifier(n_estimators=200)` | `unscaled` | `1..6` | Siap | Ensemble split acak cepat |
| `EXP-A08` | A | Main | `HistGradientBoostingClassifier` | `unscaled` | `1..6` | Siap | Fast histogram GBDT bawaan `sklearn` |
| `EXP-A09` *(opsional)* | A | Main+ | `XGBClassifier(tree_method='hist')` | `xgb_ready` | **`0..5`** | Perlu install (`53,16 MB`) | Menunggu persetujuan pengguna |
| `EXP-A10` *(opsional)* | A | Main+ | `LGBMClassifier` | `unscaled` | `0..5` | Perlu install (`1,30 MB`) | Menunggu persetujuan pengguna |

---

## 2. Tahap 7 — Eksperimen Lanjutan, Tuning, Hierarkis, Fitur & Ensemble

| Exp ID | Track | Deskripsi Eksperimen | Preprocessor / Konfigurasi | Target Hipotesis | Dependency |
| --- | --- | --- | --- | --- | --- |
| `EXP-A11` | A | Tuning top-3 model Track A (`SVC` linear/RBF, `LogReg` C/penalty, `HGBC`/`XGBoost`) | *Inner* `StratifiedGroupKFold` (`RandomizedSearchCV` / `Optuna 5.1.0`, `0,42 MB`) | Meningkatkan Macro F1 & `SITTING` Recall bebas kebocoran test | Siap (Optuna opsional) |
| `EXP-A12` | A | Ablasi ringan `class_weight='balanced'` pada top-2 model (non-sintetis, tanpa ROS/SMOTE) | Sesuai model | Memeriksa efek bobot kelas terhadap `WALKING_DOWNSTAIRS` & `SITTING` | Siap |
| `EXP-B01` | B | Hierarchical 2-Stage (**Hard Routing**) menggunakan top-1/top-2 base estimator | Stage 1 (`Static/Dynamic`), Stage 2a (`SIT/STD/LAY`), Stage 2b (`WK/WU/WD`) — fit per fold! | Menguji apakah fokus pada 3 kelas statis menekan error `SITTING ↔ STANDING` (RQ2) | Siap |
| `EXP-B02` | B | Hierarchical 2-Stage (**Soft Probability Chaining**) $P(c)=P(g)P(c\mid g)$ | Sama, wajib base model berprobabilitas | Memitigasi propagasi error absolut Stage 1 | Siap |
| `EXP-C01` | C | Reduksi redundansi `CorrelationPruner(0.95)` dan `(0.90)` pada top-2 model | Fit di dalam `Pipeline` per fold (`~252` / `~202` fitur) | Menguji stabilitas/kecepatan vs kontrol 561 fitur | Siap |
| `EXP-C02` | C | `PCA(0.95)` dan `PCA(0.99)` pada `LogReg`, `SVC`, dan `KNN` | `build_pca_preprocessor` per fold (`~100` / `~177` PC) | Menguji dampak hilangnya multikolinearitas pada model jarak/kernel | Siap |
| `EXP-C03` | C | Seleksi fitur `RFE(n=100, step=50)` / `SelectKBest` di dalam `Pipeline` | Fit eksklusif per training fold | Perbandingan parsimoni jumlah fitur vs 561 | Siap |
| `EXP-C04` | C | **Sensor & Domain Ablation** (`acc_body` only, `acc_gravity` only, `gyro` only, `acc_body+gravity`, `acc+gyro`) | Subset kolom deterministik dari `features_catalog_disambiguated.csv` | Menguji langsung kontribusi giroskop & gravitasi terhadap `SITTING vs STANDING` (RQ3) | Siap |
| `EXP-D01` | D | **Soft `VotingClassifier`** (kombinasi 3 keluarga beragam terkuat dari Track A/C) | Bobot seragam (dan opsi bobot divalidasi di inner CV) | Menekan variansi error antar-subjek dibanding model tunggal | Siap |
| `EXP-D02` *(opsional)* | D | **`StackingClassifier`** dengan OOF manual berbasis **`StratifiedGroupKFold`** + meta-learner `LogReg` | Tanpa `cv=int` default (cegah bocor subjek!) | Memeriksa apakah meta-learner mengungguli soft voting | Siap |
| `EXP-E01` *(opsional)* | E | **Raw Signal 1D-CNN** `(N, 9, 128)` — 6-kelas langsung (PyTorch CPU) | `RawSignalStandardizer` per fold; **tanpa** rotasi `≥15°`, scaling agresif, mag-warp `total_acc` | Membandingkan sinyal mentah vs 561 fitur secara adil *subject-disjoint* (RQ4) | Perlu `torch` CPU (`126,03 MB`) |
| `EXP-E02` *(opsional)* | E | Ablasi augmentasi ringan CNN (*time warping* `σ ≤ 0,10` atau *jitter* `σ ≤ 0,01×std` di train fold saja) | Sama dengan `EXP-E01` | Uji terbatas sesuai `AUGMENTATION_EXPERIMENT_PLAN.md` | Perlu `torch` CPU |

---

## 3. Tahap 8 — Final Model Evaluation (Satu Kali)

| Exp ID | Deskripsi | Data Evaluasi | Catatan |
| --- | --- | --- | --- |
| `EXP-FINAL` | Fit ulang **1 model terpilih** (+ opsional pembanding langsung 1 baseline `SVC-RBF` / `LogReg` untuk referensi Anguita 2013 tanpa tuning ulang!) pada seluruh `train` (`7.352`, 21 subjek), lalu evaluasi **satu kali** | **Official Test Set** (`2.947`, 9 subjek disjoint) | Sertakan metrik lengkap, confusion matrix, `SITTING` breakdown, waktu inferensi, explainability (`permutation_importance`), dan **unit test terpisah** `src/reminder.py` pada data sintetis berlabel. |

---

## 4. Ringkasan Artefak Tracking per Eksperimen (Wajib Dicatat Mulai Tahap 6)

Setiap `EXP-*` menyimpan ke `outputs/experiments/` (folder/JSON terversi):
`exp_id`, `model`, `pipeline_cfg`, `hyperparams`, `cv_scheme`, `seed`, `train_time_sec`, `infer_time_ms_per_sample`, `cv_macro_f1_mean/std/oof`, `cv_accuracy_oof`, `cv_bal_acc_oof`, `cv_macro_prec/rec_oof`, `cv_sitting_prec/rec/f1_oof`, `sit_to_stand_oof`, `stand_to_sit_oof`, `per_subject_scores_21.csv`, dan `oof_predictions.npy`.
