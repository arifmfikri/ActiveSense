# BASELINE_REPORT.md — Hasil Baseline Benchmarking (5-Fold `StratifiedGroupKFold`)

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 6 — Baseline Model and Benchmarking  
**Tanggal:** 25 Desember 2026  
**Lingkungan:** `.venv\Scripts\python.exe` (Python `3.15.3`, `scikit-learn 1.10.0`, `xgboost 3.5.0`, `lightgbm 4.7.0`, `optuna 5.1.0`)  
**Kode & Notebook:** `src/modeling.py`, `notebooks/05_baseline_benchmarking.ipynb` (**0 error**, durasi 17m01s, `OMP_NUM_THREADS=4`, tanpa *hyperparameter tuning*)  
**Artefak:** `outputs/tables/baseline_comparison.csv`, `baseline_fold_details.csv`, `baseline_hierarchical_stage1_diag.csv`, `baseline_per_class_f1_oof.csv`, `baseline_per_subject_scores.csv`, `baseline_stat_tests.csv`, `outputs/experiments/baseline_oof_predictions.csv`, `baseline_configs.json`, `outputs/figures/baseline_comparison.png`, `18_baseline_confusion_matrices_top4.png`  
**Status Anti-Leakage:** **`X_test`, `y_test`, dan `subject_test` tidak dimuat sama sekali.** Seluruh skor di bawah adalah **CV validation score** (`train` only, 21 subjek, 5 fold subject-disjoint, default tanpa ROS/SMOTE).

---

## 1. Catatan Rekayasa & Kompatibilitas API (Python 3.15.3)

1. **Instalasi & smoke test:** `xgboost 3.5.0`, `lightgbm 4.7.0`, dan `optuna 5.1.0` seluruhnya lulus instalasi dan *smoke test* di Python 3.15.3 (sisa ruang disk `B:` = **13,17 GB** bebas). `requirements.txt` telah diperbarui.
2. **Nama fitur LightGBM:** `LightGBM` menolak karakter JSON khusus (`( ) ,`) pada nama fitur UCI HAR; diperbaiki di dalam `make_lgbm()` menggunakan `prep.set_output(transform='default')` sehingga menerima `np.ndarray` tanpa mengubah nama kolom dataset asli.
3. **Konversi label `XGBoost`/`LightGBM`:** Label dikonversi `1..6 → 0..5` saat `fit`, lalu dikembalikan ke `1..6` sebelum evaluasi dan penyimpanan OOF.
4. **Deprekasi `SVC(probability=True)` (`sklearn 1.9+`):** Diganti dengan `CalibratedClassifierCV(SVC(kernel='rbf', random_state=42), method='sigmoid', cv=5, ensemble=False)` (Platt scaling internal; `train_time` mencakup biaya CV kalibrasi internal).
5. **Pencegahan *OpenMP spin-wait*:** Pengujian *probe* Fold 1 menunjukkan `n_jobs=-1` memicu *thread contention* ekstrem; dibatasi ke `n_jobs=4` (`XGBoost`/`LightGBM`), `n_jobs=6` (`RF`/`ET`), `n_jobs=1` (`VotingClassifier`), dan `OMP_NUM_THREADS=4`.

---

## 2. Tabel Perbandingan Lengkap 19 Model Baseline (`baseline_comparison.csv`)

Diurutkan berdasarkan **Macro F1 Mean → `SITTING` Recall → Balanced Accuracy → Stabilitas (std terendah) → Waktu Training**. *Seluruh waktu training & inferensi mencakup langkah preprocessing `Pipeline`.*

| Rank | Exp ID | Model | Keluarga | Acc Mean | Macro Prec | Macro Rec | **Macro F1 Mean ± Std** | W. F1 | Bal. Acc | `SIT` Prec | **`SIT` Rec** | `SIT` F1 | OOF `SIT→STD` / `STD→SIT` | Total Fit (s) | Inf (ms/row) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `EXP-A03` | **`LogisticRegression`** | Classical | 0,9356 | 0,9408 | 0,9345 | **0,9348 ± 0,0384** | 0,9359 | 0,9345 | 0,9141 | **0,9154** | 0,9099 | `100 / 114` | **5,0** | **0,010** |
| 2 | `EXP-B02` | `Hier-LogReg (Soft)` | Hierarchical | 0,9313 | 0,9375 | 0,9310 | 0,9312 ± 0,0438 | 0,9318 | 0,9310 | 0,9175 | 0,9148 | **0,9131** | `97 / 103` | **3,1** | 0,032 |
| 3 | `EXP-B01` | `Hier-LogReg (Hard)` | Hierarchical | 0,9313 | 0,9375 | 0,9310 | 0,9312 ± 0,0438 | 0,9318 | 0,9310 | 0,9175 | 0,9148 | **0,9131** | `97 / 103` | **3,2** | 0,031 |
| 4 | `EXP-D04` | `Vote(ET+XGB, Soft)` | Voting | 0,9309 | 0,9381 | 0,9299 | 0,9289 ± 0,0423 | 0,9302 | 0,9299 | 0,9041 | 0,8913 | 0,8913 | `138 / 137` | 96,1 | 0,072 |
| 5 | `EXP-D06` | `Vote(RF+SVM, Soft)` | Voting | 0,9291 | 0,9328 | 0,9291 | 0,9275 ± 0,0289 | 0,9289 | 0,9291 | 0,9087 | 0,8964 | 0,8969 | `125 / 125` | 64,7 | 0,772 |
| 6 | `EXP-A05` | **`SVC (RBF)`** | Classical | 0,9271 | 0,9303 | 0,9274 | 0,9254 ± **0,0280** | 0,9269 | 0,9274 | 0,9075 | 0,8995 | 0,8982 | `121 / 125` | 44,1 | 0,715 |
| 7 | `EXP-A07` | **`ExtraTrees`** | Ensemble | 0,9253 | 0,9310 | 0,9234 | 0,9222 ± 0,0364 | 0,9245 | 0,9234 | **0,9180** | 0,8716 | 0,8877 | `151 / 110` | **4,8** | 0,051 |
| 8 | `EXP-A09` | **`XGBoost`** (`n=100`) | Boosting | 0,9246 | 0,9336 | 0,9229 | 0,9216 ± 0,0472 | 0,9237 | 0,9229 | 0,9002 | 0,8912 | 0,8892 | `139 / 143` | 92,9 | 0,016 |
| 9 | `EXP-A08` | `HistGradBoosting` | Boosting | 0,9236 | 0,9329 | 0,9224 | 0,9211 ± 0,0487 | 0,9227 | 0,9224 | 0,8847 | 0,8933 | 0,8825 | `137 / 164` | 104,2 | 0,019 |
| 10 | `EXP-D02` | `Vote(RF+XGB, Soft)` | Voting | 0,9237 | 0,9331 | 0,9219 | 0,9205 ± 0,0479 | 0,9227 | 0,9219 | 0,8980 | 0,8920 | 0,8882 | `137 / 148` | 114,8 | 0,079 |
| 11 | `EXP-A10` | `LightGBM` (`n=100`) | Boosting | 0,9227 | 0,9323 | 0,9212 | 0,9201 ± 0,0514 | 0,9220 | 0,9212 | 0,8916 | 0,8876 | 0,8831 | `144 / 154` | 75,0 | 0,017 |
| 12 | `EXP-D03` | `Vote(ET+XGB, Hard)`\* | Voting | 0,9248 | 0,9345 | 0,9218 | 0,9197 ± 0,0490 | 0,9226 | 0,9218 | 0,8918 | 0,9133 | 0,8955 | `110 / 161` | 92,8 | 0,074 |
| 13 | `EXP-D01` | `Vote(RF+XGB, Hard)`\* | Voting | 0,9180 | 0,9291 | 0,9151 | 0,9132 ± 0,0530 | 0,9161 | 0,9151 | 0,8764 | 0,9115 | 0,8866 | `112 / 185` | 107,4 | 0,074 |
| 14 | `EXP-D05` | `Vote(RF+SVM, Hard)`\* | Voting | 0,9182 | 0,9266 | 0,9157 | 0,9129 ± 0,0446 | 0,9159 | 0,9157 | 0,8621 | 0,9438\* | 0,8948 | `65 / 212` | 63,5 | 0,788 |
| 15 | `EXP-A06` | `RandomForest` | Ensemble | 0,9069 | 0,9191 | 0,9034 | 0,9021 ± 0,0607 | 0,9058 | 0,9034 | 0,8823 | 0,8949 | 0,8811 | `120 / 173` | 19,0 | 0,046 |
| 16 | `EXP-B03` | `Hier-RF (Soft)` | Hierarchical | 0,9063 | 0,9180 | 0,9029 | 0,9017 ± 0,0592 | 0,9053 | 0,9029 | 0,8895 | 0,8890 | 0,8815 | `128 / 162` | 21,9 | 0,135 |
| 17 | `EXP-A04` | `KNN (k=5)` | Classical | 0,8666 | 0,8769 | 0,8629 | 0,8641 ± 0,0288 | 0,8660 | 0,8629 | 0,8464 | 0,7353 | 0,7826 | `333 / 132` | 0,5 | 0,102 |
| 18 | `EXP-A02` | `DecisionTree` | Baseline | 0,8393 | 0,8413 | 0,8323 | 0,8310 ± 0,0619 | 0,8387 | 0,8323 | 0,8339 | 0,8332 | 0,8254 | `200 / 230` | 20,8 | 0,007 |
| 19 | `EXP-A01` | `Dummy (most_freq)` | Baseline | 0,1911 | 0,0319 | 0,1667 | 0,0535 ± 0,0024 | 0,0614 | 0,1667 | 0,0000 | 0,0000 | 0,0000 | `0 / 0` | 0,1 | 0,002 |

*(\***Artefak tie-break Hard Voting 2-model:** Pada `EXP-D01`, `EXP-D03`, dan `EXP-D05`, saat dua estimator berbeda suara antara `SITTING (4)` dan `STANDING (5)`, `VotingClassifier(voting='hard')` memilih label indeks terkecil (`4 = SITTING`), mendongkrak `SITTING` Recall secara artifisial hingga `94,38%` di `EXP-D05` sekaligus menjatuhkan `SITTING` Precision ke `86,21%` dengan `212` false-positive `STD→SIT`. Untuk Tahap 7, gunakan **soft voting** atau **jumlah estimator ganjil**.)*

---

## 3. Temuan Analisis Kunci (Fakta & Implikasi Metodologi)

1. **Klasifikasi Hierarkis Dua Tahap vs Direct 6-Kelas:**
   - **Stage 1 gate (`Static vs Dynamic`)** sangat akurat: `Hier-LogReg` mencapai **`99,90%`** (hanya `7` salah dari `7.352` window; hanya `1` `SITTING` tersasar ke `Dynamic`); `Hier-RF` mencapai `99,49%` (`39` salah).
   - Output `EXP-B01` (Hard) dan `EXP-B02` (Soft) **identik** karena probabilitas Stage 1 sangat ekstrem sehingga *soft chaining* tidak mengubah prediksi.
   - **Temuan tak terduga pada `LAYING` (`18_baseline_confusion_matrices_top4.png`):** `Hier-LogReg` justru **memperbaiki** `SITTING ↔ STANDING` (`97/103` vs `100/114` flat `LogReg`; `SITTING` F1 naik `0,9098 → 0,9129`), **namun menurunkan `LAYING` secara tajam** (`67` salah ke `STANDING`, `8` ke `SITTING`; F1 `0,9846 → 0,9659`) dibanding flat `LogReg` (`29` ke `STANDING`, `4` ke `SITTING`).
2. **Komplementaritas Kuat Linear vs Tree/Boosting (`baseline_per_class_f1_oof.csv`):**
   - **Model Linear (`LogReg`, `Hier-LogReg`)** unggul pada **`SITTING` vs `STANDING`** (F1 `0,910–0,913`) dan aktivitas dinamis (`WK/WU/WD` `0,924–0,949`), tetapi membuat error pada **`LAYING`** (F1 `0,966–0,985`).
   - **Model Boosting (`XGBoost`, `HGBC`, `LightGBM`)** mencapai **`LAYING` F1 = `1,0000` (100% sempurna, 1.407/1.407)**, tetapi lebih lemah pada **`SITTING ↔ STANDING`** (F1 `0,884–0,890`; `137–151` `SIT→STD`).
   - *Hipotesis kuat untuk Tahap 7:* **Soft Voting / Hybrid** yang menggabungkan **`LogReg` / `SVC` + `XGBoost` / `ExtraTrees`** (belum diuji di Tahap 6!) sangat berpeluang menggabungkan `LAYING ≈ 100%` milik tree/boosting dengan `SITTING/STANDING` superior milik linear/SVM.
3. **Uji Statistik Tiga Lapis (`baseline_stat_tests.csv`, acuan `#1 EXP-A03`):**
   - Pada uji primer **per-subjek `n = 21` (Wilcoxon + Holm-Bonferroni)**, **tidak ada perbedaan signifikan** antara `EXP-A03` dan 10 model peringkat teratas (`p_holm ≥ 0,822` untuk semuanya). Namun `SVC (RBF)` (`16/21` menang untuk LogReg, `p_raw = 0,082`, CI95 `[-0,38, +2,53] pp`) dan `Vote(RF+SVM, Soft)` (`15/21`, `p_raw = 0,089`) menunjukkan kecenderungan tipis di bawah `LogReg`.
   - Sebaliknya, **McNemar OOF** menghasilkan `p < 0,0003` pada hampir semua pembanding non-linear (`ExtraTrees`, `XGBoost`, `HGBC`, `LightGBM`), membuktikan secara langsung peringatan Tahap 5 bahwa *window overlap 50%* membuat McNemar terlalu optimistis akibat autokorelasi temporal!

---

## 4. Kandidat Terpilih untuk Tuning (Tahap 7 — 4 Model Beragam)

Sesuai urutan kriteria (**Macro F1, `SITTING` Recall, Balanced Accuracy, Stabilitas, Efisiensi**):

| Kandidat | Exp ID | Alasan Metodologis Pemilihan | Target Tuning Tahap 7 |
| --- | --- | --- | --- |
| 1. **`LogisticRegression`** | `EXP-A03` | Peringkat **#1 Macro F1** (`93,48%`), **#1 single `SITTING` Recall** (`91,54%`), sangat cepat (`5,0 s`, `0,010 ms/row`). | `C`, `penalty` (`l1`/`l2`/ElasticNet), *solver*, `class_weight`, serta cek `PCA`/`CorrelationPruner`/`Hier-LogReg` (`LAYING` error!). |
| 2. **`SVC` (RBF & Linear)** | `EXP-A05` | **Stabilitas tertinggi** (`std = ±2,80%`), *family* benchmark Anguita et al. (2013), `SITTING` Recall baik (`89,95%`). | `C`, `gamma` (RBF) dan perbandingan langsung `kernel='linear'`, serta `PCA(0.95/0.99)`. |
| 3. **`XGBoost`** | `EXP-A09` | Boosting tunggal terbaik (`92,16%`), **`LAYING` F1 = `1,0000`**, inferensi sangat cepat (`0,016 ms/row`). | `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `n_estimators` (Optuna + inner `StratifiedGroupKFold`). |
| 4. **`ExtraTrees`** | `EXP-A07` | Bagging tunggal terbaik (`92,22%`, `4,8 s`), **`SITTING` Precision tertinggi (`91,80%`)**, stabilitas baik (`±3,64%`), sukses menopang `Vote(ET+XGB, Soft)`. | `n_estimators`, `max_features`, `min_samples_leaf`, `max_depth`, lalu diuji bersama `LogReg`/`SVC`/`XGBoost` dalam **Soft Voting ganjil (3-model)** & **ablasi sensor Track C**. |

*(Catatan: `RandomForest` default tertinggal ~2 pp dari `ExtraTrees`, dan `HistGradBoosting`/`LightGBM` berada tipis di belakang `XGBoost` dengan waktu fit serupa sehingga difokuskan ke 1 booster utama `XGBoost` demi efisiensi eksperimen Tahap 7.)*
