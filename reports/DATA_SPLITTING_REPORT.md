# DATA_SPLITTING_REPORT.md — Laporan Strategi Pemisahan Data & Verifikasi Anti-Leakage

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 4 — Data Preprocessing and Feature Engineering  
**Tanggal:** 25 Desember 2026  
**Modul Implementasi:** `src/validation.py`, diverifikasi dalam `notebooks/03_preprocessing.ipynb` (**0 error**)

---

## 1. Official Train / Test Split (Terkunci)

| Split | Jumlah Window | Proporsi Window | Jumlah Subjek | Daftar `subject_id` | Status Penggunaan |
| --- | ---: | ---: | ---: | --- | --- |
| **Train** | 7.352 | 71,39% | 21 (70,00%) | `[1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30]` | Training & 5-fold CV validation (Tahap 3–7). |
| **Official Test** | 2.947 | 28,61% | 9 (30,00%) | `[2, 4, 9, 10, 12, 13, 18, 20, 24]` | **TERKUNCI** — hanya dibuka satu kali pada Tahap 8 (Final Model Evaluation). |
| **Overlap Subjek** | — | — | **0** | — | Terverifikasi `assert` otomatis. |

---

## 2. Perbandingan Skema Subject-Aware Cross-Validation (`train` Only)

Sesuai dokumentasi resmi `scikit-learn`, `random_state=42` pada `StratifiedGroupKFold` hanya aktif ketika `shuffle=True`. Dilakukan perbandingan langsung antara `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` dan `GroupKFold(n_splits=5)` pada `train` (`outputs/tables/cv_sgkf_vs_groupkfold_comparison.csv`):

| Splitter | Min / Max Val Rows | Subjek per Fold | Max Std Proporsi Kelas (%) | Mean Std Proporsi Kelas (%) | Overlap Subjek |
| --- | --- | --- | ---: | ---: | ---: |
| **`StratifiedGroupKFold(5, shuffle=True, seed=42)`** | `1.382` / `1.633` | `[4, 4, 5, 4, 4]` | **1,309%** | **0,711%** | **0** |
| `GroupKFold(5)` | `1.410` / `1.685` | `[4, 4, 4, 4, 5]` | 1,849% | 1,238% | **0** |

**Keputusan:** Memilih **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`** sebagai splitter CV standar seluruh eksperimen Tahap 6–7, karena memberikan keseimbangan proporsi kelas lintas fold yang lebih ketat (`mean std 0,711%` vs `1,238%`; `max std 1,309%` vs `1,849%`) sembari tetap menjamin nol overlap subjek dan ukuran fold yang seimbang (`1.382–1.633` window).

---

## 3. Rincian Fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`

| Fold | #Subjek | Subject ID (Validasi) | Total Row | WK (%) | WU (%) | WD (%) | SIT (%) | STD (%) | LAY (%) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | `[15, 21, 25, 30]` | 1.528 | 245 (16,03) | 225 (14,73) | 207 (13,55) | 271 (17,74) | 275 (18,00) | 305 (19,96) |
| 2 | 4 | `[1, 5, 16, 23]` | 1.387 | 261 (18,82) | 202 (14,56) | 197 (14,20) | 228 (16,44) | 255 (18,39) | 244 (17,59) |
| 3 | 5 | `[7, 8, 11, 17, 19]` | 1.633 | 277 (16,96) | 234 (14,33) | 216 (13,23) | 284 (17,39) | 305 (18,68) | 317 (19,41) |
| 4 | 4 | `[6, 14, 26, 28]` | 1.422 | 229 (16,10) | 211 (14,84) | 189 (13,29) | 259 (18,21) | 270 (18,99) | 264 (18,57) |
| 5 | 4 | `[3, 22, 27, 29]` | 1.382 | 214 (15,48) | 201 (14,54) | 177 (12,81) | 244 (17,66) | 269 (19,46) | 277 (20,04) |

*(Sumber: `outputs/tables/cv_sgkf_shuffled_seed42_folds.csv`.)*

---

## 4. Hasil Automated Anti-Leakage Checks (`src/validation.py`)

Seluruh pemeriksaan otomatis berikut **LULUS (`AssertionError` = 0)** di `03_preprocessing.ipynb`:

1. **`subject_id` tidak ada di daftar fitur `X`:** `PASS` (`subject_id_in_features = False`).
2. **Official `train` vs `test` subject overlap = 0:** `PASS` (`train_test_subject_overlap = 0`).
3. **Setiap validation fold bebas berbagi subjek dengan training fold:** `PASS` (5 dari 5 fold memiliki `subject_overlap = 0`).
4. **Setiap subjek latih muncul tepat 1 kali di validation lintas 5 fold:** `PASS` (`each_subject_validated_once = True`).
5. **Seluruh 6 kelas hadir di setiap validation fold:** `PASS`.
6. **Test set tidak digunakan untuk fitting preprocessing:** `PASS` (`X_test_ro` dihapus dari memori setelah pengecekan skema baca-saja sebelum pipeline diuji).
7. **Isolasi fitting `StandardScaler` di Fold 1:** `PASS` (`mean_` cocok eksak dengan `X_tr_f1` [`max_abs_diff = 0,0`], **berbeda** dari gabungan `train+val` [`max_abs_diff = 0,0350`]).
8. **Isolasi fitting `RawSignalStandardizer` di Fold 1:** `PASS` (statistik kanal cocok eksak dengan `r_tr_f1`; rata-rata kanal validasi tidak nol).

*(Catatan window overlap 50%: karena setiap subjek berada eksklusif di satu split/fold, tidak ada potongan sinyal tumpang tindih 50% yang bocor antara training dan validation maupun antara train dan test — menghindari kelemahan split stratified acak pada window ber-overlap yang ditemukan pada audit Prathama et al., 2026.)*
