# FINAL_EVALUATION_REPORT.md — Evaluasi Akhir Official Test Set & Validasi Reminder

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 8 — Final Model Evaluation (Single-Shot Locked Test Evaluation)  
**Tanggal:** 25 Desember 2026  
**Protokol:** Official test set UCI HAR v1.0 (**`2.947` window, `9` subjek disjoint**: `[2, 4, 9, 10, 12, 13, 18, 20, 24]`, overlap dengan `21` subjek latih = **`0`**) dievaluasi tepat **satu kali** tanpa refit, retuning, perubahan threshold, maupun perubahan bobot ensemble.  
**Model Final (`final_model.joblib`):** Salinan *bit-identical* dari Primary Champion pra-registrasi **`ENS-SV-4M`** (`champion_ens_sv_4m.joblib`, SHA-256 `044ad65ac47cb539efa03bb8ea736ad5ab9d433f59a457908ec9ef5cc961dde2`).  
**Sumber Eksekusi:** [08_final_evaluation.ipynb](../notebooks/08_final_evaluation.ipynb) (**0 error**), `outputs/tables/final_*.csv`, `classification_report.csv`, `outputs/experiments/final_test_predictions.csv`, dan `tests/test_reminder.py` (`10/10 OK`).

---

## 1. Ringkasan Kinerja 6 Model Pra-Registrasi (Official Test Set vs 5-Fold CV)

| Exp ID | Role Pra-Registrasi | Fitur | Test Acc | Test Macro Prec | Test Macro Rec | **Test Macro F1** | Test W. F1 | Test Bal. Acc | Cohen's κ | Macro OvR AUC\* | CV Macro F1 ± Std (`n=21`) | Δ Test−CV (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ENS-SV-4M`** | **Primary Champion (`final_model.joblib`)** | 561 | **96,54%** | **96,70%** | **96,44%** | **96,52%** | **96,53%** | **96,44%** | **0,9584** | **0,9989** | **94,35 ± 3,72%** | +2,17 |
| `HYB-XGBLAY-LR` | Co-Candidate (Hybrid / Efisiensi) | 561 | 96,17% | 96,41% | 96,09% | 96,17% | 96,16% | 96,09% | 0,9539 | 0,9964 | 94,19 ± 3,62% | +1,98 |
| `TUN-SVC` | Best Single (561 fitur) | 561 | 96,17% | 96,32% | 96,07% | 96,15% | 96,15% | 96,07% | 0,9539 | 0,9923 | 93,79 ± 3,83% | +2,36 |
| `TUN-SVC-RBF` | Ref Kernel RBF (Anguita 2013) | 561 | 94,94% | 95,04% | 94,85% | 94,92% | 94,94% | 94,85% | 0,9392 | 0,9931 | 93,33 ± 3,35% | +1,58 |
| `TC-RFE100-LR` | Best Reduced (100 fitur)\*\* | 100 | 95,55% | 95,83% | 95,47% | 95,57% | 95,54% | 95,47% | 0,9466 | 0,9980 | 93,97 ± 3,26% | +1,61 |
| `EXP-A03` | Jangkar Baseline (`LogReg alpha=1,0`) | 561 | 95,49% | 95,77% | 95,35% | 95,46% | 95,48% | 95,35% | 0,9457 | 0,9976 | 93,48 ± 3,84% | +1,98 |

*\*Catatan kalibrasi probabilitas untuk ROC-AUC OvR: `LogReg` dan `XGBoost` mengeluarkan probabilitas soft-max/log-loss langsung; `ExtraTrees` memakai proporsi vote daun; `SVC` (`linear` maupun `rbf`) dikalibrasi secara **group-aware** melalui `CalibratedClassifierCV(method='sigmoid', cv=StratifiedGroupKFold(4), ensemble=False)` pada 21 subjek latih; `ENS-SV-4M` merata-ratakan keempat probabilitas tersebut; `HYB-XGBLAY-LR` memakai *soft probability chaining* `P(grup)·P(kelas|grup)`.*  
*\*\*Catatan `TC-RFE100-LR`: Skor CV `93,97%` (Tahap 7) dihitung dengan RFE di-fit **di dalam masing-masing training fold**. Saat evaluasi `X_test`, seluruh 100 fitur (termasuk 4 kolom disambiguasi `__idx303`, `__idx412`, `__idx461`, `__idx490`) diverifikasi cocok eksak dengan `rfe100_selected_features_full_train.csv`.*

- **Konsistensi CV vs Test:** Seluruh 6 model meraih skor official test **`+1,58` s.d. `+2,36 pp` lebih tinggi** daripada rata-rata 5-fold CV. Ini konsisten dengan varians antar-subjek (`std CV ±3,3–3,8%` pada `n=21` subjek; beberapa subjek latih seperti `subject 16`/`28` lebih menantang daripada rata-rata `9` subjek test) dan **bukan** indikasi leakage. **Pemilihan `final_model.joblib = ENS-SV-4M`** tetap murni mengikuti pra-registrasi CV (`94,35%`), sekaligus secara kebetulan juga menjadi peringkat #1 pada official test (`96,52%` Macro F1, `96,54%` Accuracy).

Visualisasi: [model_comparison.png](../outputs/figures/model_comparison.png).

---

## 2. Evaluasi Per-Kelas & Per-Subjek (`n = 9` Subjek Test)

### 2.1 Per-Kelas Primary Champion `ENS-SV-4M` (`classification_report.csv`)

| Kelas | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `WALKING` | 0,9630 | 0,9960 | 0,9792 | 496 |
| `WALKING_UPSTAIRS` | 0,9660 | 0,9660 | 0,9660 | 471 |
| `WALKING_DOWNSTAIRS` | 0,9901 | 0,9548 | 0,9721 | 420 |
| **`SITTING`** | **0,9712** | **0,8941** | **0,9311** | **491** |
| `STANDING` | 0,9137 | 0,9756 | 0,9436 | 532 |
| `LAYING` | 0,9981 | **1,0000** | **0,9991** | 537 |

### 2.2 Ringkasan Per-Subjek (`n = 9`, `final_per_subject_scores.csv`)

| Exp ID | Subj MF1 Mean ± Std (Min – Max) | Subj `SIT` Rec Mean ± Std (Min – Max) | Total `LAY→STD` (`n=9` subj) |
| --- | --- | --- | ---: |
| **`ENS-SV-4M`** | **96,24 ± 3,58%** (89,63% – **100,00%**) | **88,82 ± 12,73%** (62,96% – 100,00%) | **0** |
| `HYB-XGBLAY-LR` | 95,88 ± 4,09% (89,18% – 99,33%) | 88,08 ± 12,17% (66,67% – 100,00%) | **0** |
| `TUN-SVC` | 95,87 ± 3,54% (89,31% – 99,35%) | 88,28 ± 12,96% (61,11% – 100,00%) | **0** |
| `TUN-SVC-RBF` | 94,53 ± 4,51% (85,74% – 99,23%) | 88,54 ± 10,05% (66,67% – 100,00%) | **0** |
| `TC-RFE100-LR` | 95,21 ± 4,83% (85,11% – 100,00%) | 86,32 ± 13,41% (62,96% – 100,00%) | **0** |
| `EXP-A03` | 95,19 ± 4,21% (86,50% – 99,51%) | 87,14 ± 13,13% (64,81% – 100,00%) | **4** *(100% di `subject 10`)* |

**Validasi hipotesis `LAYING → STANDING` (Data Latih → Data Uji):**  
Di data latih, 29/29 kesalahan `LAY→STD` pada `EXP-A03` terkonsentrasi pada 2 subjek (`subject 16` & `28`). Pola serupa **terbukti kembali di official test set**: **4/4** kesalahan `LAY→STD` pada `EXP-A03` berasal dari satu subjek saja (`subject 10`, `4/58 = 6,90%`; 8 subjek lain `0/479`). Sebaliknya, **seluruh 5 model tuned/hybrid/RFE (`ENS-SV-4M`, `HYB-XGBLAY-LR`, `TUN-SVC`, `TUN-SVC-RBF`, `TC-RFE100-LR`) mencatat `0` error `LAY→STD` di seluruh 9 subjek test.**

Rincian `ENS-SV-4M` per subjek: `subject 24` mencapai **`100,00%` (381/381)**, `subject 13` **`99,35%`**, `subject 2` `98,65%`, `subject 20` `98,36%`, `subject 12` `96,58%`, `subject 18` `96,42%`, `subject 4` `95,87%`, `subject 9` `91,31%` (`SIT` Rec `78,0%`), dan **`subject 10` tersulit** di **`89,63%`** (`SIT` Rec `62,96%`, `20` `SIT→STD`).

---

## 3. Analisis Confusion Matrix

Visualisasi: [final_confusion_matrix.png](../outputs/figures/final_confusion_matrix.png) dan [final_confusion_matrix_comparison.png](../outputs/figures/final_confusion_matrix_comparison.png).

- **`ENS-SV-4M` (`2.845 / 2.947` benar, `102` salah):**
  - **Paling mudah:** `LAYING` (`537/537`, 100,0%), diikuti `WALKING` (`494/496`, 99,6%).
  - **Paling sulit:** `SITTING` (`439/491`, 89,4% — **`49` ke `STANDING`**, `2` ke `WALKING_UPSTAIRS`, `1` ke `LAYING`).
  - **Kebingungan antar-dinamis (tanpa bocor ke statis):** `W_UP → WALK` (`14`), `W_DOWN → W_UP` (`14`), `W_DOWN → WALK` (`5`).
  - **Bocor lintas statis ↔ dinamis:** hanya **`2`** sampel dari `2.947` (`SITTING → W_UP`).
- **Perbandingan Tiga Pendekatan:**
  - *Direct 6-class* (`EXP-A03`): `133` salah (`58` `S→St`, `14` `St→S`, `4` `L→St`, `23` `W_UP→W`, `19` `W_DOWN→W_UP`).
  - *Hybrid Hierarchical* (`HYB-XGBLAY-LR`): `113` salah (`55` `S→St`, `13` `St→S`, **`0` `L→St`**, **`LAYING` 100% sempurna FP=0 FN=0**, `W_DOWN` naik ke `97,4%` [`409/420`], tetapi `W_UP → W` sedikit tinggi [`29`]).
  - *Soft Voting Ensemble* (`ENS-SV-4M`): **`102` salah** (`49` `S→St`, `13` `St→S`, **`0` `L→St`**, `W_UP→W` ditekan ke `14`), menyeimbangkan error paling rapi di seluruh 6 kelas.

---

## 4. Evaluasi Khusus Kelas `SITTING` (`n = 491` Window Test)

| Exp ID | TP | FP Total (`STD / LAY / DYN`) | FN Total (`→STD / →LAY / →DYN`) | Precision | Recall | F1 |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| **`ENS-SV-4M`** | **439** | **13** (`13 / 0 / 0`) | **52** (`49 / 1 / 2`) | **97,12%** | **89,41%** | **93,11%** |
| `HYB-XGBLAY-LR` | 435 | **13** (`13 / 0 / 0`) | 56 (`55 / 0 / 1`) | 97,10% | 88,59% | 92,65% |
| `TUN-SVC` | 436 | 18 (`18 / 0 / 0`) | 55 (`53 / 1 / 1`) | 96,04% | 88,80% | 92,28% |
| `TUN-SVC-RBF` | 436 | 39 (`39 / 0 / 0`) | 55 (`54 / 0 / 1`) | 91,79% | 88,80% | 90,27% |
| `TC-RFE100-LR` | 427 | 19 (`19 / 0 / 0`) | 64 (`62 / 1 / 1`) | 95,74% | 86,97% | 91,14% |
| `EXP-A03` | 430 | 14 (`14 / 0 / 0`) | 61 (`58 / 1 / 2`) | 96,85% | 87,58% | 91,98% |

**Implikasi terhadap Sistem Pengingat Aktivitas Fisik:**
- **False Positive `SITTING` (`13` dari `2.456` non-sitting = `0,53%`):** seluruhnya berasal dari `STANDING`. Risiko *false alarm* rendah secara agregat; bila terjadi sesaat, *temporal smoothing* `3/5` menekannya.
- **False Negative `SITTING` (`52` dari `491` = `10,59%`, terkonsentrasi di subjek tertentu seperti `subject 10` sebesar `37,04%`):** pada pengguna yang gaya duduk/posisi ponsel pinggangnya menyerupai `STANDING`, rangkaian salah `SITTING → STANDING` panjang (> `60 s`) dapat menghambat akumulasi timer atau me-reset timer prematur. Mitigasi utama adalah *grace period* (`T_reset = 60 s`) dan kalibrasi personal pada riset lanjutan.

---

## 5. Interpretabilitas Model (Diagnostik Post-Hoc, Tanpa `shap`)

Visualisasi: [final_interpretability.png](../outputs/figures/final_interpretability.png); tabel: `final_interpretability_top25.csv`, `final_interpretability_sit_vs_std_top15.csv`.

- **Top Global (`permutation_importance` post-hoc pada komponen `LogReg` `ENS-SV-4M` di `X_test`, `n_repeats=5`, Macro F1):** `tBodyGyroJerk-entropy()-Y` (`0,51 pp`, `33` tetangga `|r| ≥ 0,90`), `tBodyAccJerk-entropy()-Z` (`0,47 pp`, `85` tetangga), `tBodyGyroMag-iqr()` (`0,47 pp`, `46` tetangga), `tBodyGyroMag-min()` (`0,42 pp`, `0` tetangga), `fBodyGyro-entropy()-Y` (`0,40 pp`, `68` tetangga).
- **Top `SITTING vs STANDING` (`HYB-XGBLAY-LR` Stage-2b binary `LogReg` `|coef|`, scaled):** didominasi fitur **gyroscope** (`tBodyGyroJerk-entropy()-X` `2,776`, `tBodyGyroJerk-arCoeff()-X,2` `1,416`, `tBodyGyroJerk-iqr()-X` `1,404`, `tBodyGyroJerk-arCoeff()-X,3` `1,209`) **dan gravitasi sumbu Y** (`tGravityAcc-mean()-Y` `1,138`, `min()-Y` `1,134`, `max()-Y` `1,115`, `angle(Y,gravityMean)` `1,104`).
- **Bukti *Multicollinearity Ghosting* (`8.206` pasangan `|r| ≥ 0,90` di `X_train`):** `tBodyGyroJerk-entropy()-X` memiliki **`33` tetangga `|r| ≥ 0,90`** dan `pi_lr_posthoc_mean = −0,0389` (`−3,89 pp` saat diacak sendirian pada `LogReg` 561-fitur!) berbanding `+0,0912` (`+9,12 pp`) pada `TC-RFE100-LR` yang telah dipangkas. Hal ini menunjukkan bobot linear besar saling mengompensasi antar-fitur berkorelasi sehingga *permutation importance* tunggal **tidak boleh** ditafsirkan sebagai hubungan kausal maupun peringkat mutlak.

---

## 6. Kompleksitas Model & Kelayakan Konseptual Smartphone

| Exp ID | Fitur | Ukuran Disk | Full-Train Fit | Total Infer (`2.947` win) | Latensi/Window | % Stride `1.280 ms` | Kompleksitas Kualitatif |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`ENS-SV-4M`** | 561 | 14,64 MB | 15,67 s | 795,2 ms | 0,270 ms | 0,0211% | `O(d·K + n_sv·d + T·D)` — 4 model paralel konseptual |
| **`HYB-XGBLAY-LR`** | 561 | **0,11 MB** | **1,39 s** | 135,2 ms | 0,046 ms | 0,0036% | Sangat ringan (`3×LogReg + 1×XGBoost` dangkal) |
| `TUN-SVC` | 561 | 3,60 MB | 3,55 s | 414,2 ms | 0,141 ms | 0,0110% | Menengah (support vectors × 561) |
| `TUN-SVC-RBF` | 561 | 6,41 MB | 7,76 s | 1.970,9 ms | 0,669 ms | 0,0523% | Paling lambat (kernel RBF tiap SV) |
| **`TC-RFE100-LR`** | **100** | **0,03 MB** | 7,15 s | **20,2 ms** | **0,007 ms** | **0,0005%** | Ultra-ringan (100 perkalian skalar/kelas) |
| `EXP-A03` | 561 | 0,05 MB | 1,26 s | 34,5 ms | 0,012 ms | 0,0009% | Ultra-ringan |

**Trade-off (bukan klaim deployment mobile):**
- **`ENS-SV-4M`** unggul `+0,35 pp` Macro F1 dan `+0,81 pp` `SITTING` Recall di atas `HYB-XGBLAY-LR`, namun **`134×` lebih besar** (`14,64` vs `0,11 MB`) dan **`5,9×` lebih lambat** (`0,270` vs `0,046 ms/window`).
- **`TC-RFE100-LR`** hanya **`27 KB`** dengan **82% lebih sedikit fitur** dan latensi `0,007 ms/window`, tetap melampaui baseline 561-fitur `EXP-A03` (`95,57%` vs `95,46%`), namun mengorbankan `SITTING` Recall (`86,97%` vs `89,41%`).
- *Penting:* Seluruh waktu inferensi di atas diukur pada CPU laptop x86-64 **di luar biaya ekstraksi 561 fitur FFT/filter**; belum dilakukan deployment Android, konversi ONNX/TFLite, maupun profiling baterai/termal smartphone.

---

## 7. Perbandingan Objektif dengan Penelitian Terdahulu

| Studi | Dataset & Sensor | Fitur / Input | Protokol Split / Evaluasi | Accuracy | Macro F1 | `SITTING` Recall | `LAYING` Recall |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Proyek Ini (`ENS-SV-4M`)** | UCI HAR v1.0 (waist Acc+Gyro, 50 Hz, 30 subj) | 561 fitur | **5-fold `StratifiedGroupKFold` CV (`n=21`)** + **Official Test (`n=9` disjoint)** | CV `~94,47%` / **Test `96,54%`** (`2.845/2.947`) | CV `94,35%` / **Test `96,52%`** | CV `91,66%` / **Test `89,41%`** | **Test `100,0%`** (`537/537`) |
| **Anguita et al. (2013)** | UCI HAR v1.0 (sama) | 561 fitur | 10-fold CV + **Official Test (`n=9` disjoint)** | Tercetak `96%` (**hitung ulang Tabel 4: `96,37%`**, `2.840/2.947`) | Tdk dilaporkan | Tercetak `88%` (**hitung ulang: `87,98%`**, `432/491`) | `100,0%` (`537/537`) |
| **Minarno et al. (2021)** | UCI HAR v1.0 *(selisih `Table 2`: `7.415/2.996`)* | Raw `(128, 9)` 1D-CNN | **`"validation data"` ambigu** (`2.947` sampel; **bukan** confirmed held-out) | Tercetak `97%` (Tabel 5: `97,01%`) | Tdk dilaporkan | Tercetak `94,1%` *(jika Tabel 5 ter-transposisi: **`93,69%`**)* | Tercetak `98,9%` *(kolom: `100%`)* |
| **Prathama et al. (2026)** | **HARTH v2.0** *(berbeda: 31 subj, 15 kls, 2× AX3 paha+punggung, tanpa gyro, IR `3.652:1`)* | Raw `(128, 6)` / STFT | **`80:10:10 stratified`** *setelah* overlap 50% (**risiko leakage tinggi**) | A Soft `96,21%`; C Soft `95,58%`; B Soft `90,63%` | A Soft **`88,17%`**; C Soft `85,05%`; B **Hard `66,81%` → Soft `63,11%` (`−3,70 pp`)**\* | Tidak setara protokol | Tidak setara protokol |

*\*Catatan audit terverifikasi ulang langsung dari PDF lokal `papers/Prathama_2026.pdf` hlm. 294 Tabel 1: pada Model B, soft labeling **menurunkan** Macro F1 (`66,81% → 63,11%`, `−3,70 pp`), **menurunkan** Macro Precision (`67,05% → 65,47%`, `−1,58 pp`), dan **menurunkan** Macro Recall (`66,83% → 62,30%`, `−4,53 pp`); pada Model C, Macro Precision turun `86,50% → 84,70%` (`−1,80 pp`).*

---

## 8. Validasi Sistem Pengingat (`src/reminder.py`) & Trace Test Read-Only

- **Unit test sintetis (`tests/test_reminder.py`, modul standar `unittest`):** **`10/10 OK` (`0,022 s`)** mencakup: (1) akumulasi `SITTING` kontinu dengan `stride=1,28 s`, (2) transisi `WALKING`, (3) *grace period* `STANDING` `T_reset = 60 s`, (4) transisi `LAYING`, (5) peredaman *false sitting* sesaat via smoothing `3/5`, (6) pemicu tepat di `>= 2.700 s` (45 menit simulasi), (7) supresi *cooldown* `600 s` dan pemicu ulang, (8) *missing prediction* (`PAUSED_MISSING` saat gap `> 5 s`, reset saat gap `> 300 s`), (9) anti hitung-ganda overlap 50% (`dt_eff` di-cap ke `1,28 s`, menolak timestamp mundur), dan (10) gate confidence opsional. *(Seluruhnya **data sintetis pengujian**, bukan data aktual.)*
- **Simulasi trace *end-to-end* baca-saja (`subject 24`, `ENS-SV-4M`, `reminder_test_trace_summary.csv`):** `381` window (`486,4 s` span simulasi), `68` true `SITTING`, `68` pred `SITTING`, `68` smoothed `SITTING`, **`max_accumulated_sitting_sec = 43,52 s`** (`34 × 1,28 s`, sesuai 1 sesi protokol lab), `trigger_count_45min = 0`, `final_state = IDLE_ACTIVE`.
- **Batasan tegas:** Ambang **45 menit (`2.700 s`)** adalah parameter simulasi rekayasa (**bukan** klaim/rekomendasi medis), dan rekaman laboratorium pendek UCI HAR (~7–8 menit/subjek) **tidak membuktikan** reliabilitas deteksi duduk kontinu 45 menit di dunia nyata.

---

## 9. Verifikasi Integritas Akhir

- `outputs/models/final_model.joblib` = salinan *bit-identical* `champion_ens_sv_4m.joblib` (SHA-256 cocok, reload & prediksi identik di `X_test`).
- Tidak ada retuning, refit, maupun perubahan bobot/threshold pasca-pembukaan `X_test`.
- Track E (`1D-CNN`) tetap **ditunda** sebagai pekerjaan lanjutan; `PyTorch` dan `shap` tidak dipasang.
