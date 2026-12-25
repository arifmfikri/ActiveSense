# HYPERPARAMETER_TUNING_REPORT.md — Tahap 7: Model Training, Tuning, Track C & Ensembles

**Tanggal:** 2026-12-25  
**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Protokol Validasi:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` berbasis `subject_id` (exclusively pada **official training set**: `7.352` sampel, `21` subjek).  
**Status Official Test Set:** `X_test`, `y_test`, dan `subject_test` **100% terkunci** (tidak dimuat maupun disentuh pada `06_hyperparameter_tuning.ipynb` maupun `07_final_training.ipynb`).  
**Sumber Angka:** Seluruh metrik berasal dari eksekusi nyata [06_hyperparameter_tuning.ipynb](../notebooks/06_hyperparameter_tuning.ipynb) (**0 error**, 31m53s) dan [07_final_training.ipynb](../notebooks/07_final_training.ipynb) (**0 error**, 46s), tersimpan pada `outputs/tables/` dan `outputs/experiments/`.

---

## 1. Diagnosa Kebocoran `LAYING → STANDING` pada Baseline `LogisticRegression` (`EXP-A03`)

### Fakta Eksperimen
Pada baseline `EXP-A03` (`alpha=1,0`, equivalen `C=1,0`, `LAYING` OOF F1 = `0,9846`), terdapat **29** error `LAYING → STANDING` dan **4** error `LAYING → SITTING`.

| `subject_id` | `laying_total` | `laying_to_stand` | `err_pct` |
| --- | ---: | ---: | ---: |
| **16** | 70 | **18** | **25,71%** |
| **28** | 80 | **11** | **13,75%** |
| 19 subjek lainnya | 1.257 | **0** | **0,00%** |

- **100% (29/29)** kesalahan `LAYING → STANDING` berasal dari hanya **2 dari 21 subjek latih** (`subject 16` dan `subject 28`).
- Delapan fitur dengan selisih rata-rata absolut terbesar (`|mean diff|`) antara jendela `LAYING → STANDING` vs `LAYING` benar:
  1. `tGravityAcc-mean()-Y` (`1,1025`)
  2. `tGravityAcc-max()-Y` (`1,0798`)
  3. `tGravityAcc-min()-Y` (`1,0795`)
  4. `angle(Y,gravityMean)` (`0,8645`)
  5. `tGravityAcc-energy()-Z` (`0,7177`)
  6. `tGravityAcc-correlation()-Y,Z` (`0,7169`)
  7. `tBodyGyro-correlation()-X,Y` (`0,6845`)
  8. `tGravityAcc-energy()-Y` (`0,6713`)

### Trade-off Regularisasi `alpha (= 1/C)` (`tuning_logreg_alpha_sweep.csv`)

| `alpha` | `equiv_C` | OOF Macro F1 | `SITTING` Recall | `LAYING` Recall | `LAY→STD` | `SIT→STD` | `STD→SIT` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,01 | 100,0000 | 0,9270 | 0,8974 | 0,9837 | **11** | 120 | 123 |
| 0,10 | 10,0000 | 0,9303 | 0,9012 | **0,9844** | 12 | 109 | 113 |
| 0,50 | 2,0000 | 0,9360 | 0,9114 | 0,9780 | 26 | 101 | 113 |
| 1,00 | 1,0000 | 0,9359 | 0,9137 | 0,9765 | 29 | 100 | 114 |
| **3,00** | **0,3333** | **0,9365** | **0,9152** | 0,9773 | 29 | **98** | 116 |
| 10,00 | 0,1000 | 0,9348 | 0,9106 | 0,9758 | 32 | 104 | 120 |
| 30,00 | 0,0333 | 0,9317 | 0,9044 | 0,9794 | 27 | 112 | 124 |
| 100,00 | 0,0100 | 0,9275 | 0,8888 | 0,9751 | 34 | 130 | 127 |

- **Interpretasi:** Melonggarkan regularisasi (`alpha = 0,01–0,10`) menekan `LAY→STD` dari `29` menjadi `11–12`, tetapi memicu overfitting antar-subjek sehingga `SITTING` Recall turun (`−1,25` s.d. `−1,63 pp`) dan OOF Macro F1 turun (`−0,56` s.d. `−0,89 pp`). Sebaliknya, regularisasi terlalu kuat (`alpha ≥ 10`) menurunkan keduanya.
- **Hipotesis kerja (belum dibuktikan kausalitasnya):** Orientasi gravitasi sumbu Y smartphone pada `subject 16` dan `28` selama `LAYING` kemungkinan menyimpang ke arah postur tegak, sehingga model linear global kesulitan memisahkan tanpa bantuan boundary non-linear berbasis tree/boosting.

Visualisasi: [20_logreg_alpha_laying_tradeoff.png](../outputs/figures/20_logreg_alpha_laying_tradeoff.png).

---

## 2. Ringkasan Optuna TPE Tuning (82 Trial, 21 Pruned)

Konfigurasi: `TPESampler(seed=42)`, `MedianPruner`, `n_jobs=1` pada wrapper Optuna, batas thread OpenMP (`OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `MKL_NUM_THREADS=4`), `n_jobs=4` (`XGBoost`), `n_jobs=6` (`ExtraTrees`/`RandomForest`). Objective: rata-rata Macro F1 pada 5-fold `StratifiedGroupKFold`. API `scikit-learn 1.10.0` menggunakan `alpha = 1/C` dan `l1_ratio=0.0` pada `LogisticRegression`; `SVC` terbaik dikalibrasi ulang secara **group-aware** menggunakan inner `StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)`.

| Model | Trial (Pruned) | Durasi Cari | Hyperparameter Terbaik (`tuned_best_params.json`) | Macro F1 Baseline | Macro F1 Tuned CV | Delta |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `LogReg` | 24 (1) | 120,7 s | `alpha=1.6013`, `class_weight=None` | 93,48% | 93,58% | +0,10 pp |
| `SVC` *(best overall)* | 20 (3) | 174,8 s | `kernel='linear'`, `C=0.0946`, `class_weight=None` *(+GrpCal)* | 92,54% *(RBF)* | **93,79%** | **+1,25 pp** |
| `SVC_RBF` *(ref)* | *(subset di atas)* | — | `kernel='rbf'`, `C=14.4645`, `gamma=1.115e-4`, `class_weight='balanced'` *(+GrpCal)* | 92,54% | 93,33% | +0,79 pp |
| `ExtraTrees` | 16 (8) | 152,1 s | `n_est=400`, `max_depth=28`, `max_features='sqrt'`, `mss=5`, `msl=4` | 92,22% | 92,01% | **−0,21 pp** |
| `RandomForest` | 10 (5) | 569,1 s | `n_est=250`, `max_depth=30`, `max_features='log2'`, `mss=5`, `msl=1`, `cw=None` | 90,21% | 91,96% | **+1,75 pp** |
| `XGBoost` | 12 (4) | 610,8 s | `n_est=140`, `max_depth=3`, `lr=0.1627`, `subsample=0.680`, `colsample=0.270`, `mcw=7`, `reg_lambda=0.749` | 92,16% | **93,78%** | **+1,62 pp** |

Catatan jujur:
- `SVC` **kernel linear** (`93,79%` terkalibrasi, `93,73%` skor pencarian tanpa kalibrasi) melampaui `SVC` **kernel RBF** terbaik (`93,33%` terkalibrasi, `93,38%` skor pencarian) dengan biaya inferensi **4,2× lebih cepat** (`0,131` vs `0,548 ms/sampel`).
- `ExtraTrees` tuned mengalami **regresi ringan** (`−0,21 pp`, meskipun std turun `3,64% → 3,20%`) karena `min_samples_leaf=4` menurunkan `SITTING` Recall (`87,47%`).
- `XGBoost` memperoleh lonjakan terbesar di kelas boosting (`+1,62 pp`) ketika pohon dibatasi dangkal (`max_depth=3`), `min_child_weight=7`, dan `colsample_bytree=0,270` (mengurangi overfitting terhadap fitur kolinear antar-subjek).
- Catatan log minor: muncul `FutureWarning` `scikit-learn` pada `precision_recall_fscore_support` (akan berubah default `average` di 1.12; kode sudah memakai pemanggilan eksplisit) — tidak memengaruhi nilai numerik.

---

## 3. Perbandingan Lengkap: Tuned, Hybrid Hierarchical, Track C & Ensembles (5-Fold CV)

| Rank | Exp ID | Model | Family | Macro F1 Mean ± Std | Acc Mean | Bal Acc | `SIT` Prec | `SIT` Rec | `SIT` F1 | `LAY` F1 OOF | `S→St` | `St→S` | `L→St` | Fit (s) | Inf (ms/row) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `ENS-SV-4M` | **SoftVote(LR+SVC+ET+XGB)** | Ensemble | **94,35 ± 3,72%** | **94,47%** | **94,38%** | 92,24% | 91,66% | 91,48% | 0,9965 | 99 | 109 | 1 | 66,2 | 0,2578 |
| 2 | `ENS-SV-3M` | SoftVote(LR+SVC+XGB) | Ensemble | 94,28 ± 3,71% | 94,39% | 94,29% | 92,13% | 92,19% | 91,71% | 0,9954 | 93 | 111 | 5 | 56,9 | 0,1634 |
| **3** | `HYB-XGBLAY-LR` | **Hybrid(S1:LR, LAY:XGB, S/S:LR)** | HybridHier | 94,19 ± 3,62% | 94,34% | 94,22% | 91,64% | **92,47%** | **91,73%** | **0,9986** | 97 | 109 | **0** | 7,5 | 0,0505 |
| 4 | `ENS-SV-LRXGB` | SoftVote(LR+XGB) | Ensemble | 94,18 ± 4,00% | 94,27% | 94,19% | **92,59%** | 90,97% | 91,32% | 0,9911 | 106 | **103** | 15 | 43,1 | 0,0322 |
| 5 | `ENS-WSV-3M` | WeightedSV(0.45LR+0.25SVC+0.30XGB) | Ensemble | 94,11 ± 3,84% | 94,21% | 94,11% | 92,10% | 92,12% | 91,65% | 0,9925 | 94 | 111 | 13 | 56,9 | 0,1634 |
| 6 | `HYB-ETLAY-LR` | Hybrid(S1:LR, LAY:ET, S/S:LR) | HybridHier | 94,02 ± 3,50% | 94,16% | 94,05% | 91,76% | 91,27% | 91,15% | 0,9933 | 97 | 109 | **0** | 5,8 | 0,1126 |
| **7** | `TC-RFE100-LR` | **LogReg + RFE(100, step=50)** | TrackC | 93,97 ± 3,26% | 94,11% | 94,00% | 92,00% | 91,90% | 91,51% | 0,9908 | **89** | 107 | 5 | 28,2 | **0,0072** |
| 8 | `TUN-SVC` | SVC (linear, Tuned+GrpCal) | Tuned | 93,79 ± 3,83% | 93,95% | 93,79% | 91,54% | 92,19% | 91,42% | 0,9957 | 93 | 116 | **0** | 13,8 | 0,1312 |
| 9 | `TUN-XGB` | XGBoost (Tuned) | Tuned | 93,78 ± 4,05% | 93,92% | 93,85% | 92,31% | 90,26% | 90,72% | 0,9933 | 114 | 109 | 7 | 38,9 | 0,0211 |
| 10 | `ENS-STACK-4M` | Stacking(LR+SVC+ET+XGB → LR) | Ensemble | 93,67 ± 4,34% | 93,84% | 93,70% | 92,48% | 90,61% | 90,83% | 0,9968 | 113 | 109 | **0** | 66,2 | 0,2578 |
| 11 | `ENS-SV-LRET` | SoftVote(LR+ET) | Ensemble | 93,63 ± 3,71% | 93,74% | 93,64% | 92,01% | 91,18% | 91,13% | 0,9864 | 102 | 110 | 24 | 13,5 | 0,1055 |
| 12 | `TUN-LR` | LogReg (Tuned) | Tuned | 93,58 ± 3,69% | 93,66% | 93,56% | 91,46% | 91,94% | 91,23% | 0,9850 | 95 | 115 | 28 | **4,2** | 0,0111 |
| 13 | `TC-CP90-LR` | LogReg + CorrPruner(0.90) | TrackC | 93,36 ± 3,83% | 93,35% | 93,42% | 89,56% | 88,52% | 88,36% | 0,9893 | 138 | 131 | 9 | 23,8 | 0,0056 |
| 14 | `TUN-SVC-RBF` | SVC (RBF, Tuned+GrpCal) | Tuned | 93,33 ± 3,35% | 93,45% | 93,38% | 90,79% | 89,50% | 89,58% | 0,9943 | 126 | 125 | **0** | 26,2 | 0,5483 |
| 15 | `TC-CP95-LR` | LogReg + CorrPruner(0.95) | TrackC | 93,33 ± 3,65% | 93,36% | 93,39% | 90,20% | 89,24% | 89,15% | 0,9893 | 127 | 127 | 9 | 24,1 | 0,0053 |
| 16 | `TC-PCA99-LR` | LogReg + PCA(0.99) | TrackC | 92,67 ± 3,68% | 92,73% | 92,63% | 89,61% | 90,14% | 89,35% | 0,9831 | 117 | 135 | 31 | 3,4 | 0,0165 |
| 17 | `TC-PCA95-LR` | LogReg + PCA(0.95) | TrackC | 92,11 ± 3,98% | 92,21% | 92,09% | 88,30% | 88,40% | 87,65% | 0,9875 | 141 | 141 | **0** | 3,2 | 0,0147 |
| 18 | `TUN-ET` | ExtraTrees (Tuned) | Tuned | 92,01 ± 3,20% | 92,38% | 92,14% | 92,07% | 87,47% | 89,02% | 0,9929 | 145 | 108 | **0** | 9,2 | 0,0944 |
| 19 | `TUN-RF` | RandomForest (Tuned) | Tuned | 91,96 ± 3,55% | 92,30% | 92,05% | 91,73% | 88,99% | 89,65% | 0,9922 | 123 | 114 | **0** | 10,9 | 0,0617 |
| 20 | `TC-ABL-ACC` | LogReg [All Acc, 348] | Ablation | 90,51 ± 3,98% | 90,53% | 90,59% | 84,32% | 82,11% | 82,40% | 0,9926 | 212 | 215 | **0** | 4,3 | 0,0080 |
| 21 | `TC-ABL-ACCG` | LogReg [Acc-Gravity Only, 58] | Ablation | 89,13 ± 4,26% | 89,27% | 89,20% | 84,21% | 81,55% | 81,87% | 0,9908 | 226 | 213 | **0** | 1,4 | 0,0044 |
| 22 | `TC-ABL-ACCB` | LogReg [Acc-Body Only, 290] | Ablation | 82,87 ± 3,17% | 82,29% | 82,93% | 65,29% | 61,41% | 62,44% | 0,8524 | 343 | 278 | 41 | 7,3 | 0,0067 |
| 23 | `TC-ABL-GYRO` | LogReg [Gyro Only, 211] | Ablation | 78,76 ± 1,61% | 78,20% | 79,05% | 73,62% | 75,52% | 74,49% | 0,6612 | 109 | 99 | 274 | 6,5 | 0,0059 |

*Jangkar baseline `EXP-A03` (`LogReg` default): Macro F1 `93,48 ± 3,84%`, `SIT` Rec `91,54%`, `LAY` F1 OOF `0,9846`, `S→St = 100`, `St→S = 114`, `L→St = 29`.*

Visualisasi: [19_tuned_models_comparison.png](../outputs/figures/19_tuned_models_comparison.png).

### Temuan Kunci Track C & Ablasi Sensor
1. **`TC-RFE100-LR` (`100` fitur)** melampaui seluruh model tunggal 561-fitur (`93,97 ± 3,26%`, `S→St = 89` terendah dari seluruh 23 eksperimen, `0,0072 ms/row`). Saat di-refit pada seluruh `train`, 4 dari 100 fitur terpilih adalah kolom `bandsEnergy()` terdisambiguasi (`__idx303`, `__idx412`, `__idx461`, `__idx490`), memvalidasi keputusan tidak menghapus kolom bernama duplikat pada Tahap 3–4.
2. **`CorrelationPruner(0,95/0,90)` & `PCA(0,95/0,99)`** menurunkan `SITTING` Recall (dan `PCA` menurunkan Macro F1 secara signifikan setelah Holm-Bonferroni, `p_holm ≤ 0,039`), membuktikan bahwa varians ortogonal global PCA tidak identik dengan informasi pemisah `SITTING vs STANDING`.
3. **Ablasi sensor membuktikan komplementaritas Accelerometer + Gyroscope:**
   - Membuang Gyroscope (`All Acc, 348`) menjatuhkan `SITTING` Recall dari `91,94%` → `82,11%` (`−9,83 pp`) dan Macro F1 `−3,17 pp` (`p_holm = 0,0009`).
   - Membuang komponen Gravitasi (`Acc-Body Only, 290`) menjatuhkan `SITTING` Recall menjadi `61,41%` (`−11,11 pp` Macro F1, `p_holm = 4,2×10⁻⁵`).
   - Menggunakan `Gyro Only (211)` membuat deteksi `LAYING` runtuh (`LAY` F1 `0,6612`, `LAY→STD = 274`, `−15,22 pp` Macro F1, `p_holm = 2,2×10⁻⁵`) karena giroskop tidak mengukur vektor gravitasi statis.

---

## 4. Uji Statistik per Subjek (`n = 21`) vs Baseline `EXP-A03`

Ringkasan [tuned_stat_tests_vs_A03.csv](../outputs/tables/tuned_stat_tests_vs_A03.csv) (Wilcoxon signed-rank dua sisi, *rank-biserial* `r_rb`, bootstrap berpasangan 10.000 resampel pada `n = 21` subjek, koreksi Holm-Bonferroni pada **23 uji simultan**):

| Exp ID | Δ Subj MF1 (pp) | 95% Bootstrap CI (pp) | Menang (`n/21`) | `r_rb` | `p_raw` | `p_holm` (23 uji) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ENS-SV-4M` | **+0,824** | `[+0,253, +1,505]` | 16/21 | 0,737 | **0,00485** | 0,0824 |
| `ENS-SV-3M` | +0,772 | `[+0,289, +1,338]` | 13/21 | **0,754** | **0,00497** | 0,0824 |
| `ENS-WSV-3M` | +0,601 | `[+0,232, +1,019]` | 14/21 | 0,719 | 0,00740 | 0,1110 |
| `ENS-SV-LRXGB` | +0,697 | `[−0,003, +1,307]` | **18/21** | 0,602 | 0,01417 | 0,1983 |
| `HYB-XGBLAY-LR` | +0,668 | `[+0,133, +1,203]` | 15/21 | 0,532 | 0,03192 | 0,4150 |
| `TC-RFE100-LR` | +0,379 | `[−0,265, +1,100]` | 13/21 | 0,229 | 0,37372 | 1,0000 |
| `TUN-SVC` | +0,187 | `[−0,538, +0,962]` | 12/21 | 0,126 | 0,63330 | 1,0000 |
| `TUN-XGB` | +0,233 | `[−1,008, +1,541]` | 10/21 | 0,143 | 0,58540 | 1,0000 |
| `TUN-LR` | +0,087 | `[−0,036, +0,224]` | 6/21 | 0,491 | 0,16881 | 1,0000 |
| `TC-PCA99-LR` | −0,827 | `[−1,383, −0,332]` | 3/21 | −0,732 | 0,00215 | **0,0387** |
| `TC-PCA95-LR` | −1,504 | `[−2,471, −0,696]` | 4/21 | −0,784 | 0,00085 | **0,0162** |
| `TC-ABL-ACC` | −3,168 | `[−4,253, −2,073]` | 4/21 | −0,913 | 4,10×10⁻⁵ | **0,0009** |
| `TC-ABL-ACCG` | −4,640 | `[−6,723, −2,740]` | 4/21 | −0,870 | 1,31×10⁻⁴ | **0,0026** |
| `TC-ABL-ACCB` | −11,113 | `[−13,327, −8,888]` | 1/21 | −0,991 | 1,91×10⁻⁶ | **4,20×10⁻⁵** |
| `TC-ABL-GYRO` | −15,218 | `[−18,423, −11,980]` | 0/21 | −1,000 | 9,54×10⁻⁷ | **2,19×10⁻⁵** |

**Interpretasi statistik jujur:**  
Tidak satu pun kandidat teratas lolos ambang `p_holm < 0,05` ketika dikoreksi serempak terhadap 23 uji hipotesis (`ENS-SV-4M` & `ENS-SV-3M`: `p_holm = 0,0824`). Namun demikian, **interval kepercayaan bootstrap 95% seluruh top-3 (`ENS-SV-4M`, `ENS-SV-3M`, `HYB-XGBLAY-LR`) sepenuhnya positif (> 0)** dengan ukuran efek besar (`r_rb = 0,532–0,754`) dan `p_raw < 0,005` pada `ENS-SV-4M`/`3M`. Sebaliknya, seluruh degradasi `PCA` dan ablasi sensor terbukti **signifikan secara statistik** bahkan setelah Holm-Bonferroni (`p_holm ≤ 0,0387`).

---

## 5. Model Final Tersimpan di `outputs/models/` (Siap untuk Tahap 8)

Seluruh 6 artefak telah di-refit eksklusif pada official `train` (`7.352 × 561`, `21` subjek) di [07_final_training.ipynb](../notebooks/07_final_training.ipynb) (`outputs/models/`, total **`24,83 MB`**, seluruhnya lulus verifikasi *reload* `joblib` & `predict_proba` row-sum `= 1,0`). Metadata dan SHA-256 tercatat di [model_metadata.json](../outputs/models/model_metadata.json).

| Role Pra-Registrasi | Exp ID | File Artefak | Ukuran | Full-Train Fit | CV Macro F1 | CV `SIT` Rec | CV `LAY` F1 OOF |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Primary Champion** | `ENS-SV-4M` | `champion_ens_sv_4m.joblib` | 14,64 MB | 15,67 s | **94,35 ± 3,72%** | 91,66% | 0,9965 |
| Co-Candidate (Hybrid / Sitting / Efisiensi) | `HYB-XGBLAY-LR` | `hybrid_xgb_lay_lr.joblib` | **0,11 MB** | **1,39 s** | 94,19 ± 3,62% | **92,47%** | **0,9986** |
| Best Single (561 fitur) | `TUN-SVC` | `single_svc_linear.joblib` | 3,60 MB | 3,55 s | 93,79 ± 3,83% | 92,19% | 0,9957 |
| Referensi Kernel RBF (Anguita et al. 2013) | `TUN-SVC-RBF` | `ref_svc_rbf_anguita.joblib` | 6,41 MB | 7,76 s | 93,33 ± 3,35% | 89,50% | 0,9943 |
| Best Reduced (Track C, 100 fitur) | `TC-RFE100-LR` | `trackc_rfe100_lr.joblib` | **0,03 MB** | 7,15 s | 93,97 ± 3,26% | 91,90% | 0,9908 |
| Jangkar Baseline | `EXP-A03` | `baseline_logreg_a03.joblib` | 0,05 MB | 1,26 s | 93,48 ± 3,84% | 91,54% | 0,9846 |

*Disertakan pula `rfe100_selected_features_full_train.csv` (100 fitur terpilih RFE pada full train). Pada Tahap 8, **hanya `ENS-SV-4M` yang ditetapkan sebagai Primary Champion**; lima model lain dilaporkan sebagai perbandingan ter-pra-registrasi untuk menjawab hipotesis spesifik (bukan untuk memilih ulang model di test set).*

---

## 6. Keputusan Track E (`1D-CNN` Raw Signals `(128, 9)`)

**Keputusan: DITUNDA sebagai batasan / pekerjaan lanjutan (tidak dipasang PyTorch saat ini).**

Alasan empiris dan teknis:
1. **Error dominan bersifat postural antar-subjek, bukan deteksi `LAYING` atau Static-vs-Dynamic:** `LAYING` F1 sudah mencapai `0,9965–0,9986` (`0–1` error `LAY→STD`) dan Stage 1 Static-vs-Dynamic sudah `99,90%` (Tahap 6). Error tersisa terkonsentrasi pada `SITTING ↔ STANDING` (`~206–208` jendela OOF).
2. **Risiko overfitting subjek tinggi pada `n = 21` subjek latih:** Model deep learning end-to-end dengan ribuan–jutaan parameter raw-signal berisiko menghafal karakteristik sensor/postur `16–17` subjek per fold CV dibandingkan model linear/shallow-tree ter-regularisasi.
3. **Efisiensi komputasi & ruang disk:** Sisa ruang `B:` sebesar **`13,14 GB`** (CPython `3.15.3`, CPU-only tanpa GPU; wheel `torch 2.16.0` CPU `126 MB` dan ratusan MB ter-ekstrak) serta durasi training CPU 5-fold yang jauh lebih lama dibanding model tabular (`0,05–0,26 ms/jendela`, <0,02% anggaran waktu stride `1.280 ms`).
4. **Keterbatasan komparasi literatur:** Karena validasi *Minarno et al. (2021)* mengandung ambiguitas split (`LITERATURE_REVIEW.md`), keputusan menunda CNN dinyatakan secara eksplisit; Track E hanya akan dipertimbangkan ulang apabila evaluasi akhir Tahap 8 memperlihatkan kegagalan generalisasi `SITTING vs STANDING` yang tajam.

---

## 7. Artefak Tahap 7

- Notebook: [06_hyperparameter_tuning.ipynb](../notebooks/06_hyperparameter_tuning.ipynb), [07_final_training.ipynb](../notebooks/07_final_training.ipynb)
- Modul diperbarui: [modeling.py](../src/modeling.py) (perbaikan MRO `(ClassifierMixin, BaseEstimator)` untuk kompatibilitas `VotingClassifier` `scikit-learn 1.10.0`)
- Tabel: `outputs/tables/hyperparameter_results.csv`, `tuned_model_comparison.csv`, `tuned_fold_details.csv`, `tuned_stat_tests_vs_A03.csv`, `tuning_laying_error_by_subject.csv`, `tuning_logreg_alpha_sweep.csv`
- Eksperimen: `outputs/experiments/tuned_best_params.json`, `tuned_oof_predictions.csv`
- Figur: [19_tuned_models_comparison.png](../outputs/figures/19_tuned_models_comparison.png) (legend diperbaiki ke luar plot agar bebas tumpang tindih), [20_logreg_alpha_laying_tradeoff.png](../outputs/figures/20_logreg_alpha_laying_tradeoff.png)
- Model tersimpan: `outputs/models/*.joblib` (6 file), `model_metadata.json`, `rfe100_selected_features_full_train.csv`
