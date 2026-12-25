# EDA_REPORT.md — Laporan Data Loading & Exploratory Data Analysis (UCI HAR v1.0)

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 3 — Data Loading and Exploratory Data Analysis  
**Tanggal:** 25 Desember 2026  
**Lingkungan Eksekusi:** `.venv\Scripts\python.exe` (Python `3.15.3`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`)  
**Sumber Kode:** `src/config.py`, `src/data_loader.py`, `notebooks/01_data_loading.ipynb`, `notebooks/02_eda.ipynb` (seluruh sel dieksekusi penuh dengan **0 error**)  
**Status Anti-Leakage:** `X_test.txt`, `y_test.txt`, dan `subject_test.txt` **hanya** disentuh untuk verifikasi integritas baca-saja di `01_data_loading.ipynb` (`shape`, `dtype`, `NaN`/`Inf`, rentang, dan *subject disjointness*). Seluruh EDA, statistik deskriptif, outlier, korelasi, PCA, t-SNE, analisis `SITTING vs STANDING`, dan verifikasi `StratifiedGroupKFold` di `02_eda.ipynb` dijalankan **eksklusif pada `train` (7.352 window, 21 subjek)**. Tidak ada pelatihan model, seleksi fitur, maupun tuning hyperparameter.

---

## 1. Ringkasan Eksekutif & Penutupan Item Audit Tertunda Tahap 1

| Item Pemeriksaan | Hasil Aktual | Sumber Bukti |
| --- | --- | --- |
| Integritas `train` | `(7.352, 561)`, `float64` (31,47 MB), 21 subjek, 6 kelas, 0 `NaN`, 0 `Inf`, rentang `[-1, 1]` | `outputs/tables/data_loading_summary.csv` |
| Integritas `test` (baca-saja) | `(2.947, 561)`, `float64`, 9 subjek, 6 kelas, 0 `NaN`, 0 `Inf`, rentang `[-1, 1]` | `outputs/tables/data_loading_summary.csv` |
| Subject overlap train vs test | **0 subjek** (train: `[1,3,5,6,7,8,11,14,15,16,17,19,21,22,23,25,26,27,28,29,30]`; test: `[2,4,9,10,12,13,18,20,24]`) | `01_data_loading.ipynb` |
| **18 file `Inertial Signals`** *(tertunda Tahap 1)* | Seluruh 9 train (`7.352 × 128`) & 9 test (`2.947 × 128`) bertipe `float64`, **0 `NaN`, 0 `Inf`** | `outputs/tables/inertial_signals_integrity.csv` |
| **Baris duplikat `X_train`** *(tertunda Tahap 1)* | **0** baris duplikat identik (baik `X_train` saja maupun `X_train + subject + y`); **0** kolom variansi nol (`std == 0`) atau `std < 0,01` | `01_data_loading.ipynb`, `02_eda.ipynb` |
| **42 grup `bandsEnergy()` bernama duplikat** *(tertunda Tahap 1)* | **Tidak ada pasangan kolom identik** (`allclose=False` untuk seluruh 42 grup × 3 pasangan; `MAD` min `0,019234`, rata-rata `~0,062–0,069`; `|r|` maks `0,8503`). Seluruh 561 kolom dipertahankan dengan disambiguasi `__idx{1..561}` | `outputs/tables/bands_energy_duplicate_check.csv` |
| **Verifikasi `StratifiedGroupKFold(n_splits=5)`** *(tertunda Tahap 1)* | **0 overlap subjek** di seluruh 5 fold; keenam kelas hadir seimbang di setiap fold (1 fold 5 subjek, 4 fold 4 subjek) | `outputs/tables/sgkf_5fold_distribution.csv`, `04_sgkf_fold_class_distribution.png` |

---

## 2. Data Understanding (`train` Only)

### 2.1 Struktur Kelompok 561 Fitur
- **Berdasarkan Domain:** `frequency` = **289** fitur, `time` = **265** fitur, `angle` = **7** fitur (`outputs/figures/01_feature_groups_breakdown.png`).
- **Berdasarkan Kelompok Sensor:** `accelerometer_body` = **290**, `gyroscope` = **211**, `accelerometer_gravity` = **58**, `combined_acc_gyro` = **2** (`outputs/tables/feature_groups_summary.csv`).
- **Rentang Statistik Deskriptif (561 fitur pada `X_train`):** `mean` −0,9841 s.d. 0,8304; `std` 0,0408 s.d. 0,7517; `skewness` −3,4483 s.d. 14,7061; `kurtosis` −1,8423 s.d. 376,0621 (`outputs/tables/train_feature_descriptive_stats.csv`).
- **Memori:** `31,47 MB` dalam `float64` (`15,73 MB` jika dikonversi ke `float32`; dipertahankan `float64` untuk presisi numerik karena ukuran data kecil).

### 2.2 Distribusi Kelas & Subjek
| Kelas | Kategori | Jumlah Window (Train) | Persentase |
| --- | --- | ---: | ---: |
| `WALKING` | Dynamic | 1.226 | 16,68% |
| `WALKING_UPSTAIRS` | Dynamic | 1.073 | 14,59% |
| `WALKING_DOWNSTAIRS` | Dynamic | 986 | 13,41% |
| `SITTING` | Static | 1.286 | 17,49% |
| `STANDING` | Static | 1.374 | 18,69% |
| `LAYING` | Static | 1.407 | 19,14% |
| **Total** | Dynamic 3.285 (44,68%) / Static 4.067 (55,32%) | **7.352** | **100,00%** |

- Setiap dari 21 subjek latih mencakup keenam aktivitas, dengan total window per subjek berkisar **281 hingga 409** (rata-rata `350,1 ± 35,6`, median `347`; `outputs/figures/02_train_class_distribution.png`, `03_train_subject_activity_heatmap.png`).

### 2.3 Verifikasi `StratifiedGroupKFold(n_splits=5, groups=subject_id)`
| Fold | #Subjek | Subject ID (Validasi) | Total Row | WK | WU | WD | SIT | STD | LAY |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | `[15, 21, 25, 30]` | 1.528 | 245 | 225 | 207 | 271 | 275 | 305 |
| 2 | 4 | `[1, 5, 16, 23]` | 1.387 | 261 | 202 | 197 | 228 | 255 | 244 |
| 3 | 5 | `[7, 8, 11, 17, 19]` | 1.633 | 277 | 234 | 216 | 284 | 305 | 317 |
| 4 | 4 | `[6, 14, 26, 28]` | 1.422 | 229 | 211 | 189 | 259 | 270 | 264 |
| 5 | 4 | `[3, 22, 27, 29]` | 1.382 | 214 | 201 | 177 | 244 | 269 | 277 |

Seluruh 5 fold memiliki **0 overlap subjek** dan rasio kelas seragam (`outputs/figures/04_sgkf_fold_class_distribution.png`).

---

## 3. Kualitas Data, Outlier, Korelasi, PCA, dan t-SNE (`train` Only)

### 3.1 Outlier (Aturan `1,5 × IQR`)
- Median persentase IQR outlier lintas 561 fitur adalah **1,16%**; terdapat **52 fitur** dengan outlier `> 10%` (`outputs/tables/train_outlier_summary_iqr.csv`, `outputs/figures/05_train_outlier_rates_top15.png`).
- Tiga fitur tertinggi: `tBodyAccJerk-mean()-X` (**37,79%**, IQR `0,0274`), `tBodyGyro-mean()-X` (**32,22%**, IQR `0,0329`), `tBodyGyroJerk-mean()-X` (**30,55%**, IQR `0,0363`), diikuti fitur `mean` gerak lain dan `tGravityAcc-*-X` (`~20%`).
- **Interpretasi:** Tingginya outlier IQR bukan kesalahan sensor, melainkan akibat mayoritas window statis (`55,32%`) membuat IQR fitur `mean`/jerk terpusat sangat sempit di sekitar nol, sehingga fluktuasi normal saat aktivitas dinamis jatuh di luar pagar IQR. **Outlier tidak boleh dibuang.**

### 3.2 Multikolinearitas (Matriks Korelasi Pearson `561 × 561`)
Dari **157.080** pasangan fitur unik (`outputs/tables/train_high_corr_summary.csv`, `outputs/figures/07_correlation_heatmap_key_features.png`):
- `|r| >= 0,70`: **36.564** pasangan (23,28%)
- `|r| >= 0,80`: **23.058** pasangan (14,68%)
- `|r| >= 0,90`: **8.206** pasangan (5,22%)
- `|r| >= 0,95`: **2.281** pasangan (1,45%)
- `|r| >= 0,98`: **499** pasangan (0,32%)

Redundansi tinggi ini terkonsentrasi pada statistik dispersi (`std`, `mad`, `sma`, `energy`, `iqr`) lintas domain dan antar-pasangan fitur gravitasi/sudut (`tGravityAcc-mean()-*` vs `angle(*,gravityMean)`). Ini menjadi dasar kuat untuk menguji regularisasi L2, SVM, tree ensembles, seleksi fitur, dan PCA di Track C.

### 3.3 PCA & t-SNE Eksploratif (`train` Only, `StandardScaler` hanya untuk visualisasi)
- **Variansi Kumulatif PCA (`outputs/tables/train_pca_variance_thresholds.csv`, `08_pca_explained_variance_and_2d.png`):**
  - 80% variansi → **26** PC | 90% → **63** PC | 95% → **102** PC | 99% → **179** PC.
  - PC1 (`50,8%`) memisahkan tegas aktivitas **dinamis vs statis**; pada 2D PC1–PC2, `SITTING` dan `STANDING` masih bertumpuk.
- **t-SNE (`PCA-50`, `perplexity=30`, `max_iter=1000`, `seed=42`, `09_tsne_2d_all_activities.png`):** Memisahkan `LAYING` dan ketiga kelas dinamis menjadi klaster yang cukup jelas, namun `SITTING` dan `STANDING` tetap memperlihatkan zona batas yang padat dan saling menempel.

---

## 4. Analisis Khusus `SITTING` (n=1.286) vs `STANDING` (n=1.374)

- **Uji asumsi normalitas (Shapiro-Wilk pada 5 fitur teratas):** Seluruhnya menolak normalitas (`p < 0,05`: empat fitur gravitasi/sudut teratas `p < 1e-12`, `fBodyGyro-meanFreq()-X` `p = 7,93e-5` pada `SITTING` dan `0,035` pada `STANDING`). Karena itu digunakan uji non-parametrik **Mann-Whitney U** bersama *effect size* **Cohen's *d*** dan **overlap histogram 50-bin**.

### 4.1 Top 5 Fitur Pembeda Univariat (`sitting_vs_standing_feature_stats.csv`)
| Fitur | Kelompok Sensor | `SITTING` Mean ± Std | `STANDING` Mean ± Std | Cohen's *d* | Overlap 50-bin |
| --- | --- | --- | --- | ---: | ---: |
| `tGravityAcc-max()-Y` | `accelerometer_gravity` | `0,103 ± 0,183` | `-0,197 ± 0,099` | `+2,06` | **23,1%** |
| `tGravityAcc-mean()-Y` | `accelerometer_gravity` | `0,123 ± 0,187` | `-0,182 ± 0,101` | `+2,05` | **21,7%** |
| `angle(Y,gravityMean)` | `accelerometer_gravity` | `-0,004 ± 0,134` | `0,208 ± 0,069` | `-2,01` | **22,7%** |
| `tGravityAcc-min()-Y` | `accelerometer_gravity` | `0,133 ± 0,188` | `-0,162 ± 0,101` | `+1,97` | **23,9%** |
| `fBodyGyro-meanFreq()-X` | `gyroscope` | `0,067 ± 0,239` | `-0,216 ± 0,268` | `+1,11` | **56,1%** |

*(Catatan: `mannwhitney_p` seluruh lima fitur `< 1e-140` atau underflow ke `0,0`.)*

### 4.2 Perbandingan Kelompok Sensor (`sitting_vs_standing_sensor_comparison.csv`)
| Kelompok Sensor | #Fitur | Median `|d|` | Maks `|d|` | Min Overlap | Median Overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `accelerometer_gravity` | 58 | 0,197 | **2,059** | **21,7%** | 85,8% |
| `gyroscope` | 211 | 0,158 | **1,112** | **56,1%** | 88,2% |
| `accelerometer_body` | 290 | 0,101 | 0,802 | 65,7% | 92,5% |
| `combined_acc_gyro` | 2 | 0,061 | 0,088 | 65,3% | 69,4% |

- **Temuan utama:** Sinyal orientasi gravitasi (`tGravityAcc-*-Y/Z`, `angle(Y/Z,gravityMean)`) memiliki separasi univariat terkuat (namun sangat berkorelasi satu sama lain, mis. `tGravityAcc-max()-Y` vs `mean()-Y` `r = 0,99` pada Gambar 11), diikuti fitur frekuensi/AR giroskop (`fBodyGyro-meanFreq()-X`, `tBodyGyroJerk-arCoeff()-X,1`). Akan tetapi, bahkan fitur terbaik pun masih memiliki **~22–24% overlap histogram** serta percampuran di PCA lokal 2D (Gambar 12, PC1 `37,5%` + PC2 `8,5%`, dengan segelintir window statis ekstrem di `PC1 > 100`).
- **Peringatan Ilmiah:** Pemisahan atau overlap pada grafik 1D/2D ini **tidak membuktikan** akurasi klasifikasi multivariat akhir (tidak boleh disimpulkan hanya dari grafik). Hipotesis gabungan fitur gravitasi + giroskop akan diuji secara objektif melalui ablasi sensor (Track C) dan *subject-disjoint* CV (Tahap 6–7).

---

## 5. Daftar Artefak Tahap 3

- **Kode modular:** `src/config.py`, `src/data_loader.py`, `requirements.txt` (6 paket dasar + versi tepat).
- **Notebook tereksekusi (0 error):** `notebooks/01_data_loading.ipynb`, `notebooks/02_eda.ipynb`.
- **Tabel (`outputs/tables/`, 14 file CSV):** `data_loading_summary.csv`, `feature_groups_summary.csv`, `features_catalog_disambiguated.csv`, `inertial_signals_integrity.csv`, `bands_energy_duplicate_check.csv`, `train_feature_descriptive_stats.csv`, `train_class_distribution.csv`, `train_subject_class_distribution.csv`, `sgkf_5fold_distribution.csv`, `train_outlier_summary_iqr.csv`, `train_high_corr_summary.csv`, `train_pca_variance_thresholds.csv`, `sitting_vs_standing_feature_stats.csv`, `sitting_vs_standing_sensor_comparison.csv`.
- **Grafik (`outputs/figures/`, 12 file PNG 300 DPI):** `01_feature_groups_breakdown.png` s.d. `12_sitting_vs_standing_pca_2d.png` (seluruhnya telah diperiksa secara visual: judul, label sumbu, legend, dan tata letak bersih tanpa overlap/glyph rusak).

---

## 6. Implikasi untuk Tahap 4 (Preprocessing & Feature Engineering)

1. Pertahankan seluruh **561** kolom dengan penamaan unik `__idx{1..561}` (terbukti 42 grup duplikat menyimpan nilai berbeda).
2. **Jangan** membuang outlier berbasis aturan IQR global.
3. Pertimbangkan *scaling* (`StandardScaler` / `RobustScaler`) di dalam `Pipeline` khusus untuk model linear/SVM/KNN/PCA; uji `PCA` (sekitar 63–179 PC) dan seleksi/ablasi fitur pada Track C — seluruhnya di dalam training fold `StratifiedGroupKFold(n_splits=5)`.
4. Simpan hipotesis khusus `SITTING vs STANDING` untuk diuji pada perbandingan *accelerometer-only* vs *gyroscope-only* vs *gravity+body+gyro*.
