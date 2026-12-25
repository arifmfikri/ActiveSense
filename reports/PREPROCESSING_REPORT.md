# PREPROCESSING_REPORT.md — Laporan Preprocessing & Diagnostik Feature Engineering

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 4 — Data Preprocessing and Feature Engineering  
**Tanggal:** 25 Desember 2026  
**Lingkungan:** `.venv\Scripts\python.exe` (Python `3.15.3`, `scikit-learn 1.10.0`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`)  
**Kode & Notebook:** `src/preprocessing.py`, `src/validation.py`, `notebooks/03_preprocessing.ipynb`, `notebooks/04_feature_engineering.ipynb` (seluruhnya tereksekusi dengan **0 error**)  
**Referensi API:** `Pipeline.set_output(transform="pandas")`, `ColumnTransformer`, `StandardScaler`, `StratifiedGroupKFold`, `RFE`, dan `permutation_importance` (dokumentasi resmi `scikit-learn`).

---

## 1. Keputusan Data Cleaning & Definisi Fitur/Target

Dataset **561 fitur** UCI HAR v1.0 telah melalui filter median/Butterworth, windowing 2,56 s (overlap 50%), FFT, dan ekstraksi fitur oleh pembuat dataset asli (Anguita et al., 2013). **Ekstraksi fitur tersebut tidak diulangi.**

| Pemeriksaan (`preprocessing_cleaning_audit.csv`) | Train (`7.352 × 561`) | Test (`2.947 × 561`, baca-saja) | Tindakan |
| --- | ---: | ---: | --- |
| Missing values (`NaN`) | 0 | 0 | Tidak perlu imputasi. |
| Infinite values (`Inf`) | 0 | 0 | Bersih. |
| Exact duplicate rows | 0 | *(tidak diperiksa distribusinya)* | Tidak ada drop baris. |
| Invalid labels (`∉ {1..6}`) | 0 | 0 | Bersih. |
| Dtype seluruh fitur `float64` | Ya | Ya | Dipertahankan `float64` untuk presisi numerik. |
| Konsistensi nama kolom (`list(X_tr)==list(X_te)`) | Unik (`561`) | Identik | Disambiguasi `__idx{1..561}` dipertahankan untuk 42 grup `bandsEnergy()`. |
| `subject_id` masuk ke `X` | `False` | `False` | Hanya dipakai untuk grouping CV. |
| Rentang nilai dalam `[-1, 1]` | Ya | Ya | Pra-normalisasi global dari pembuat dataset asli dicatat sebagai keterbatasan sumber. |

- **Keputusan outlier:** **52 fitur** dengan `>10%` IQR outlier **tidak dibuang**, karena disebabkan IQR sempit pada window statis dekat nol.
- **Target `y`:** 6 kelas (`1: WALKING`, `2: WALKING_UPSTAIRS`, `3: WALKING_DOWNSTAIRS`, `4: SITTING`, `5: STANDING`, `6: LAYING`).

---

## 2. Pipeline Preprocessing Modular (`src/preprocessing.py`)

Seluruh transformasi berbasis fitting dibungkus di dalam `ColumnTransformer` / `Pipeline` (output DataFrame via `.set_output(transform="pandas")` bila berlaku) agar otomatis di-fit **eksklusif pada training fold**.

| Pipeline Builder | Transformasi | Model Target | Hasil Uji Fold 1 (`5.824 × 561` → `1.528 × 561`) | Status Anti-Leakage |
| --- | --- | --- | --- | --- |
| `build_scaled_preprocessor` | `ColumnTransformer` → `StandardScaler` | Logistic Regression, KNN, SVM | `(5824, 561)` / `(1528, 561)` | **PASS** (diff mean vs train `0,0`; vs train+val `0,0350`; val max `\|col mean\| = 0,4831`) |
| `build_unscaled_preprocessor` | `ColumnTransformer` → `passthrough` | Random Forest, Extra Trees | `(5824, 561)` / `(1528, 561)` | **PASS** (identik bit-per-bit dengan input) |
| `build_xgb_preprocessor` | `ColumnTransformer` → `passthrough` *(pure sklearn)* | XGBoost *(instalasi ditunda hingga Tahap 5–6)* | `(5824, 561)` / `(1528, 561)` | **PASS** |
| `build_pca_preprocessor(0.95)` | `StandardScaler` → `PCA(0.95, random_state=42)` | Track C (linear/SVM/KNN) | `(5824, 100)` / `(1528, 100)` | **PASS** (fit hanya di Fold 1 train) |
| `CorrelationPruner(0.95)` | Custom `BaseEstimator`/`TransformerMixin` (`\|r\| ≥ 0,95` greedy drop) | Track C | `(5824, 252)` / `(1528, 252)` | **PASS** (matriks korelasi hanya di Fold 1 train) |
| `build_raw_signal_pipeline` | `RawSignalStandardizer` (Z-score per kanal `(1, 1, 9)`) | Track E opsional (1D-CNN) | `(5824, 128, 9)` / `(1528, 128, 9)` | **PASS** (train mean `≈ 0`, std `1,0`; val tidak di-refit) |

---

## 3. Verifikasi Raw Signal (`Inertial Signals`)

- **Bentuk tensor terverifikasi (`load_raw_inertial_tensor`):**
  - `train`: **`(7.352, 128, 9)`** (`float64`, `64,62 MB`, 0 `NaN`/`Inf`).
  - `test` *(cek bentuk & finiteness baca-saja saja)*: **`(2.947, 128, 9)`**, seluruhnya finite.
- **Urutan 9 kanal:** `body_acc_{x,y,z}`, `body_gyro_{x,y,z}`, `total_acc_{x,y,z}`.
- Pada Fold 1 train setelah `RawSignalStandardizer`, rata-rata seluruh 9 kanal `≈ 0` dan std `= 1,0`, sedangkan rata-rata kanal Fold 1 validasi tidak nol (mis. `total_acc_z = +0,1112`), membuktikan statistik validasi tidak bocor ke scaler.
- **Aturan isolasi:** Sinyal mentah `(N, 128, 9)` **tidak dicampur** dengan 561 fitur tabular tanpa arsitektur *multi-branch* eksplisit.

---

## 4. Diagnostik Feature Engineering (Eksklusif Fold 1 — Tanpa Test Set)

> **Catatan:** Evaluasi RF MDI, Permutation Importance, dan RFE di bawah bersifat **diagnostik eksploratif** untuk memetakan redundansi fitur sebelum Tahap 5–7 — **bukan** pelatihan model final, bukan benchmarking, dan tidak ada artefak model yang disimpan.

### 4.1 `VarianceThreshold` (`fe_variance_threshold_summary.csv`)
- `threshold=0.000` → **561** tersisa (0 dibuang)
- `threshold=0.001` → **560** (1 dibuang) | `0.005` → **556** (5 dibuang) | `0.010` → **529** (32 dibuang) | `0.020` → **482** (79 dibuang) | `0.050` → **378** (183 dibuang).

### 4.2 `CorrelationPruner` (`fe_correlation_pruning_summary.csv`, `14_correlation_pruning_and_pca_fold1.png`)
| Ambang `\|r\|` | Tersisa | Dibuang | % Tersisa | Body Acc | Gyro | Gravity | Combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,80 | 145 | 416 | 25,85% | 68 | 57 | 18 | 2 |
| 0,85 | 170 | 391 | 30,30% | 81 | 67 | 20 | 2 |
| 0,90 | 202 | 359 | 36,01% | 100 | 80 | 20 | 2 |
| **0,95** | **252** | **309** | **44,92%** | **124** | **106** | **20** | **2** |
| 0,98 | 344 | 217 | 61,32% | 177 | 145 | 20 | 2 |
| 0,99 | 434 | 127 | 77,36% | 228 | 175 | 29 | 2 |

### 4.3 `PCA` (Fold 1 Train Only, terstandar)
- `80%` variansi → **26** PC | `90%` → **62** PC | `95%` → **100** PC | `99%` → **177** PC.

### 4.4 Perbandingan Empat Metode Importance / Seleksi (`13_feature_engineering_diagnostics.png`)
- **SelectKBest (`f_classif`, 6-kelas, Fold 1 train):** Didominasi entropi akselerasi/jerk frekuensi (`fBodyAccJerk-entropy()-X`, `Y`) dan statistik sumbu-X gravitasi (`tGravityAcc-mean()-X`, `min()-X`, `max()-X`).
- **Random Forest MDI (Fold 1 train):** 10 dari 10 fitur teratas seluruhnya berasal dari `accelerometer_gravity` (`tGravityAcc-mean()-X`: `0,0367`, `min()-X`: `0,0298`, `mean()-Y`: `0,0292`, `energy()-X`: `0,0284`, `angle(X/Y,gravityMean)`).
- **Permutation Importance (Fold 1 **unseen val**, `scoring='f1_macro'`, `n_repeats=5`):** Nilai per fitur tunggal relatif kecil (`0,0013–0,0037`) akibat fitur berkorelasi saling menggantikan; puncak beralih ke `accelerometer_body` dan `gyroscope` (`fBodyAccMag-std()` `0,0037`, `tBodyAcc-correlation()-X,Y` `0,0036`, `tBodyGyro-min()-X` `0,0020`, `fBodyGyro-energy()-X` `0,0020`, dan `fBodyGyro-bandsEnergy()-9,16__idx462` `0,0014`).
- **RFE-100 (`Pipeline[StandardScaler → RFE(LogisticRegression)]`, Fold 1 train):** Komposisi sangat seimbang lintas sensor: **`gyroscope`: 46**, **`accelerometer_body`: 37**, **`accelerometer_gravity`: 17** — turut memilih fitur `bandsEnergy()` yang telah didisambiguasi (`__idx303`, `__idx311`, `__idx315`, `__idx382`, `__idx412`).
- **Irisan Top-100 antar metode:** `MDI ∩ Perm = 24`, `MDI ∩ RFE = 30`, `SKB ∩ RFE = 19`, `Perm ∩ RFE = 20`, **`keempatnya = 1`**. Rendahnya irisan lintas metode menunjukkan besarnya multikolinearitas dan menegaskan bahwa fitur **tidak boleh** dibuang prematur hanya dari satu metrik peringkat.

---

## 5. Rekomendasi untuk Tahap 5–7 (Belum Mengunci Drop Fitur)

1. Pertahankan seluruh **561 fitur** terdisambiguasi sebagai **kontrol baseline utama** (Track A & B).
2. Di Track C, uji secara objektif di dalam 5-fold CV `StratifiedGroupKFold`: `CorrelationPruner(0.95 / 0.90)`, `PCA(0.95 / 0.99)` (untuk LR/SVM/KNN), `SelectKBest` / `RFE` di dalam `Pipeline`, serta ablasi sensor (`acc_body` vs `acc_gravity` vs `gyroscope` vs gabungan).
3. Bukti bahwa `fBodyGyro-bandsEnergy()-9,16__idx462` dan beberapa kolom `bandsEnergy()` terdisambiguasi masuk peringkat atas `Permutation Importance` dan `RFE` mengonfirmasi kembali pentingnya **tidak menghapus** 84 kolom duplikat nama.
