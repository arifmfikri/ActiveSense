# FINAL_RESEARCH_REPORT.md — Laporan Penelitian Akhir

**Judul:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tanggal:** 25 Desember 2026  
**Lingkungan Reproduksi:** Python `3.15.3` (`.venv`), `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `xgboost 3.5.0`, `lightgbm 4.7.0`, `optuna 5.1.0`, `matplotlib 3.11.2`, `seaborn 0.13.2` (`RANDOM_SEED = 42`).  
**Ruang Lingkup:** Berhenti pada evaluasi akhir model pada *official test set* UCI HAR v1.0 dan validasi unit modul *reminder* terisolasi (tanpa aplikasi Android, web dashboard, maupun deployment produksi).

---

## 1. Pendahuluan

Perilaku sedentari berkepanjangan—khususnya duduk dalam durasi panjang—memotivasi pengembangan sistem pemantauan aktivitas fisik berbasis *smartphone* yang memanfaatkan sensor inersia bawaan (*accelerometer* dan *gyroscope*). Penelitian *Human Activity Recognition* (HAR) menunjukkan bahwa pengenalan aktivitas lokomosi dinamis (berjalan, naik/turun tangga) relatif mudah dicapai, sedangkan pemisahan postur statis—terutama **`SITTING` versus `STANDING`** pada *smartphone* yang terpasang di pinggang—tetap menjadi sumber kesalahan utama (Anguita et al., 2013, hlm. 441).

Selain akurasi klasifikasi mentah, pemanfaatan model HAR sebagai masukan sistem pengingat aktivitas fisik menuntut keandalan pada tingkat kelas **`SITTING`**, protokol evaluasi *subject-disjoint* bebas kebocoran data (*data leakage*), pertimbangan efisiensi komputasi, serta mekanisme *post-processing* temporal yang terpisah dari *classifier* untuk meredam prediksi palsu sesaat dan menghindari hitung-ganda *sliding window* ber-overlap.

---

## 2. Rumusan Masalah

1. Bagaimana membangun model *supervised multiclass classification* untuk mengenali enam aktivitas manusia (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) dari fitur sensor *accelerometer* dan *gyroscope* *smartphone* menggunakan protokol validasi *subject-disjoint* bebas *data leakage*?
2. Sejauh mana optimasi hyperparameter, klasifikasi hierarkis (*Static vs Dynamic*), reduksi dimensi/seleksi fitur, dan *ensemble learning* meningkatkan performa lintas-subjek—khususnya **Macro F1** dan deteksi kelas **`SITTING`**—serta mengeliminasi kesalahan **`LAYING → STANDING`**?
3. Bagaimana merancang dan memverifikasi secara unit logika *reminder* durasi duduk yang terisolasi dari model ML, mempertimbangkan overlap *window* 50%, transisi singkat, dan *missing prediction*?

---

## 3. Tujuan Penelitian

- Mengaudit secara kritis dataset UCI HAR v1.0 serta *full text* tiga publikasi referensi (Anguita et al., 2013; Minarno et al., 2021; Prathama et al., 2026).
- Merancang *pipeline* eksperimen *leak-free* berbasis `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` dan menguji kelayakan augmentasi data sebelum pemilihan model.
- Membandingkan model klasik, *ensemble*, *boosting*, hierarkis 2-tahap, serta seleksi fitur/ablasi sensor secara objektif tanpa menyentuh *official test set*.
- Mengevaluasi secara *single-shot* model terpilih (`ENS-SV-4M`) dan pembanding pra-registrasi pada *official test set* (`2.947` sampel, `9` subjek *disjoint*), lengkap dengan interpretabilitas dan analisis trade-off kompleksitas.
- Mengimplementasikan serta menguji otomatis modul `src/reminder.py` sebagai komponen terpisah menggunakan data sintetis berlabel dan simulasi *trace* baca-saja.

---

## 4. Literature Review

1. **Anguita et al. (2013) — Dataset Primer UCI HAR v1.0 (`papers/Anguita_2013.pdf`, hlm. 437–442):** Menggunakan *Samsung Galaxy S II* di pinggang (50 Hz, 30 subjek usia 19–48 tahun, protokol lab dua percobaan), *sliding window* 2,56 s (128 sampel, overlap 50%), Butterworth cutoff 20 Hz dan 0,3 Hz, serta ekstraksi **561 fitur**. Model MC-SVM OVA Gaussian (10-fold CV, *grouping* tidak dirinci) mencapai akurasi tercetak **96%** pada *official test set* (hitung ulang diagonal Tabel 4: `2.840/2.947 = 96,37%`), dengan recall **`SITTING` terendah (`87,98%`, 432/491; 57 salah ke `STANDING`)** dan `LAYING` `100%` (`537/537`).
2. **Minarno, Kusuma, & Kurniawan (2021) — Divide and Conquer 1D-CNN (`papers/Minarno_2021.pdf`, DOI `10.12928/TELKOMNIKA.v19i6.20994`, hlm. 1857–1864):** Memisahkan *Static* vs *Dynamic* memakai **sinyal mentah `(128, 9)`**, bukan 561 fitur. Melaporkan akurasi tercetak **97%** (`"validation data"`, Tabel 5 `2.859/2.947 = 97,01%`) dengan `SITTING` recall tercetak `94,1%` dan `STANDING` `95,8%`. *Audit kritis:* (a) `Table 2` mencantumkan `7.415/2.996` (selisih `+63/+49` dari UCI HAR v1.0); (b) jumlah kolom Tabel 5 cocok 100% dengan `y_test.txt` sehingga baris–kolom kemungkinan tertukar (jika kolom = aktual: `SITTING` `93,69%`, `STANDING` `94,17%`); (c) ambiguitas `"validation data"` 2.947 sampel berisiko *test-set selection*; (d) `Ref. [22]` salah kutip dan `Figure 6` hanya menampilkan CNN 2-kelas.
3. **Prathama, Milliaan, & Ghandy (2026) — Hybrid Deep Learning pada HARTH v2.0 (`papers/Prathama_2026.pdf`, DOI `10.29207/resti.v10i2.6936`, hlm. 289–297):** **HARTH v2.0 adalah dataset berbeda** dari UCI HAR (31 subjek, 15 kelas *free-living*, 2× Axivity AX3 di punggung bawah & paha kanan, **tanpa gyroscope**, *imbalance* ekstrem **`3.652:1`**, `129.996` *window*). *Angka terverifikasi langsung dari Tabel 1 hlm. 294:* Model A (*1DCNN-ResBLSTM-Attention*, `286.903` params) Soft `96,21%` Acc / `88,17%` F1(M) / `96,08%` F1(W); Model C (*Time-Reversal*, `195.127` params) Soft `95,58%` Acc / `85,05%` F1(M) / `95,53%` F1(W); Model B (*AM-DLFC* spectrogram, `294.923` params) Soft `90,63%` Acc / **`63,11%` F1(M) (turun `−3,70 pp` dari Hard `66,81%`!)** / `90,49%` F1(W). *Soft labeling* juga menurunkan Macro Precision pada Model B (`67,05% → 65,47%`, `−1,58 pp`) dan Model C (`86,50% → 84,70%`, `−1,80 pp`), serta Macro Recall Model B (`66,83% → 62,30%`, `−4,53 pp`). *Audit kritis:* split **`80:10:10 stratified` dilakukan setelah *windowing* overlap 50%**, menimbulkan risiko kebocoran subjek dan potongan sinyal antar-split sehingga tidak boleh dibandingkan setara dengan evaluasi *subject-disjoint*.

---

## 5. Dataset Description

UCI HAR v1.0 (`dataset/UCI_HAR/`, 28 file inti, `282.554.634 byte`, mengabaikan `__MACOSX/` dan `.DS_Store`):
- **Training set:** `7.352 × 561` (`float64`), `21` subjek `[1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30]`.
- **Official test set:** `2.947 × 561` (`float64`), `9` subjek `[2, 4, 9, 10, 12, 13, 18, 20, 24]`; overlap subjek = **`0`**.
- **Kelas (6):** `WALKING` (`1.226` tr / `496` te), `WALKING_UPSTAIRS` (`1.073` / `471`), `WALKING_DOWNSTAIRS` (`986` / `420`), `SITTING` (`1.286` / `491`), `STANDING` (`1.374` / `532`), `LAYING` (`1.407` / `537`).
- **Inertial Signals (18 file):** `(7.352, 128, 9)` train dan `(2.947, 128, 9)` test (`body_acc`, `body_gyro`, `total_acc` × X/Y/Z), seluruhnya finite (`0` NaN/Inf).
- **Nama fitur duplikat:** `features.txt` memiliki 477 nama unik dari 561 kolom (42 grup `bandsEnergy()` × 3). Pemeriksaan numerik membuktikan **0 pasangan identik** (`MAD` min `0,019234`, maks `|r| = 0,8503`), sehingga seluruh 561 kolom dipertahankan dengan disambiguasi `__idx{1..561}`.

---

## 6. Exploratory Data Analysis (EDA)

Seluruh EDA keputusan dilakukan eksklusif pada `train` (`7.352 × 561`, `reports/EDA_REPORT.md`):
- **Kelompok fitur:** Domain `frequency` (`289`), `time` (`265`), `angle` (`7`); sensor `accelerometer_body` (`290`), `gyroscope` (`211`), `accelerometer_gravity` (`58`), `combined_acc_gyro` (`2`).
- **Kualitas data:** `0` NaN, `0` Inf, `0` baris duplikat identik, `0` kolom `std == 0`, seluruh nilai dalam `[-1, 1]`.
- **Outlier (`1,5 × IQR`):** `52` fitur memiliki outlier `>10%` (tertinggi `tBodyAccJerk-mean()-X` `37,79%`, IQR `0,0274`) akibat mayoritas *window* statis (`55,32%`) memusatkan fitur *mean*/jerk dekat nol. **Outlier tidak dibuang.**
- **Multikolinearitas:** Dari `157.080` pasangan fitur unik, **`8.206` pasangan (`5,22%`) memiliki `|r| ≥ 0,90`**, `2.281` (`1,45%`) memiliki `|r| ≥ 0,95`, dan `499` (`0,32%`) memiliki `|r| ≥ 0,98`.
- **PCA / t-SNE eksploratif:** `90%` variansi pada `63` PC, `95%` pada `102` PC, `99%` pada `179` PC; PC1 (`50,8%`) memisahkan dinamis vs statis, sedangkan `SITTING` dan `STANDING` masih bertumpuk.
- **Univariat `SITTING vs STANDING`:** Fitur terkuat adalah `tGravityAcc-max()-Y` (`|d|=2,06`, overlap `23,1%`), `tGravityAcc-mean()-Y` (`|d|=2,05`, `21,7%`), `angle(Y,gravityMean)` (`|d|=2,01`, `22,7%`), `tGravityAcc-min()-Y` (`|d|=1,97`, `23,9%`), dan `fBodyGyro-meanFreq()-X` (`|d|=1,11`, `56,1%`).

---

## 7. Preprocessing

Diterapkan secara modular di `src/preprocessing.py` (seluruh transformasi berbasis statistik dibungkus di dalam `ColumnTransformer` / `Pipeline` per *training fold*):
- **Scaled pipeline** (`StandardScaler`): `LogisticRegression`, `KNN`, `SVC`.
- **Unscaled / passthrough pipeline:** `ExtraTrees`, `RandomForest`, `XGBoost`, `LightGBM` (`set_output(transform='default')` untuk menghindari error karakter JSON `() ,` di LightGBM).
- **Custom transformers:** `CorrelationPruner` dan `RawSignalStandardizer` (`(1, 1, 9)`).
- **Pencegahan leakage otomatis (`src/validation.py`):** Verifikasi `mean_` `StandardScaler` Fold 1 identik dengan `X_tr_f1` (`max_abs_diff = 0,0`) dan berbeda dari `train+val` (`0,0350`). `subject_id` dilarang masuk ke `X`.
- **Catatan sumber:** Normalisasi global `[-1, 1]` sudah diterapkan pembuat dataset UCI HAR sebelum publikasi; dicatat sebagai keterbatasan data asli.

---

## 8. Feature Engineering & Studi Kelayakan Augmentasi

- **Diagnostik Fold 1 (`reports/PREPROCESSING_REPORT.md`):** `CorrelationPruner(0,95)` memangkas `561 → 252` fitur; `PCA(0,95)` menghasilkan `100` PC; irisan top-100 antar `SelectKBest`, `RF MDI`, `Permutation Importance`, dan `RFE-100` hanya **`1` fitur** akibat multikolinearitas tinggi. Fitur `bandsEnergy()` terdisambiguasi (`__idx462`, `__idx303`, `__idx412`, dst.) masuk peringkat atas sehingga disambiguasi dipertahankan.
- **Studi kelayakan augmentasi (Tahap 3.5, `reports/AUGMENTATION_FEASIBILITY.md`):**
  - *Imbalance Ratio* `train` hanya **`1,427 : 1`** (entropi Shannon ternormalisasi `0,9956`; `SITTING 1.286` bukan kelas minoritas).
  - Pada 5-fold CV, `RandomOS` (+0,158 pp, `p=0,1875`) dan `SMOTE` (+0,030–0,060 pp) tidak signifikan pada `LogReg` dan **seluruhnya menurunkan** Macro F1 serta `SITTING` Recall (`0/5` fold) pada `RandomForest`.
  - Pada raw signals `(7.352, 128, 9)`, sudut centroid gravitasi `SITTING vs STANDING` hanya **`20,87°`**; rotasi 3D `15°/45°/90°` membalik orientasi `18,14% / 49,52% / 81,96%` window `SITTING`.
  - **Keputusan:** Tidak menggunakan ROS/SMOTE sebagai *default* pada fitur tabular 561; melarang rotasi agresif pada potensi Track E.

---

## 9. Validation Strategy

- **Pemisahan utama:** Official split UCI HAR (`7.352` train / `21` subjek; `2.947` test / `9` subjek *disjoint*, dikunci hingga Tahap 8).
- **Cross-validation:** **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`** (`groups=subject_id`), dipilih karena keseimbangan kelas lebih baik daripada `GroupKFold(5)` (`mean std 0,711%` vs `1,238%`, `max std 1,309%` vs `1,849%`) dengan **0 overlap subjek** dan ukuran fold `1.382–1.633` window (`reports/DATA_SPLITTING_REPORT.md`).
- **Uji statistik (Tahap 5–7):** Uji primer berbasis **per-subjek (`n = 21`)** (Wilcoxon signed-rank, *rank-biserial*, bootstrap berpasangan 10.000×, koreksi Holm-Bonferroni) karena daya uji `n=5` fold terbatas (`p_min = 0,0625`) dan McNemar OOF terlalu optimistis akibat autokorelasi overlap 50%.

---

## 10. Algorithm Comparison

Berdasarkan audit kelayakan wheel Python 3.15.3 (`reports/ALGORITHM_RESEARCH.md`): `xgboost 3.5.0`, `lightgbm 4.7.0`, dan `optuna 5.1.0` kompatibel dan dipasang; `catboost` tidak memiliki wheel `cp315`. Kandidat mencakup keluarga baseline (`Dummy`, `DecisionTree`), linear/kernel/distance (`LogReg`, `SVC` linear & RBF, `KNN`), tree/boosting (`RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `XGBoost`, `LightGBM`), hierarkis 2-tahap (`Static vs Dynamic`), *voting/stacking*, dan Track C. **Track E (`1D-CNN` raw signals)** ditunda sebagai pekerjaan lanjutan karena `LAYING` dan Stage 1 sudah >99,6%, risiko overfitting tinggi pada `21` subjek latih CPU-only, dan batas ruang disk (`B:` ~13,14 GB bebas).

---

## 11. Baseline Benchmarking

19 model dievaluasi tanpa tuning pada 5-fold `StratifiedGroupKFold` (`reports/BASELINE_REPORT.md`, `05_baseline_benchmarking.ipynb`, 0 error):
- `#1 EXP-A03 LogisticRegression`: Macro F1 **`93,48 ± 3,84%`**, `SIT` Rec `91,54%`, `LAY` F1 `0,9846` (`5,0 s`).
- `#2–3 EXP-B02/B01 Hier-LogReg Soft/Hard`: `93,12 ± 4,38%`, Stage 1 **`99,90%`** (`7/7.352` salah), `SIT` F1 `0,9131`, tetapi `LAYING` turun ke `0,9659` (`67` `L→St`).
- `#4 EXP-D04 Vote(ET+XGB, Soft)`: `92,89 ± 4,23%`. `#6 EXP-A05 SVC (RBF)`: `92,54 ± 2,80%` (std terendah). `#7 EXP-A07 ExtraTrees`: `92,22 ± 3,64%`. `#8 EXP-A09 XGBoost`: `92,16 ± 4,72%` (**`LAYING` F1 = `1,0000`**!). `#15 RF`: `90,21%`. `#17 KNN`: `86,41%`. `#18 DT`: `83,10%`. `#19 Dummy`: `5,35%`.
- *Temuan metodologis:* Hard voting 2-model (`D01/D03/D05`) memunculkan bias *tie-break* ke indeks terkecil (`4=SITTING`). Uji per-subjek `n=21` tidak signifikan antar top-10 (`p_holm ≥ 0,822`), sementara McNemar OOF memberi `p < 0,0003` (terlalu optimistis).

---

## 12. Model Training

Refit akhir dilakukan pada seluruh official `train` (`7.352 × 561`, `21` subjek) di `notebooks/07_final_training.ipynb` (0 error, 46 s) untuk **6 model pra-registrasi** di `outputs/models/` (total **`24,83 MB`**, seluruhnya lulus verifikasi reload `joblib` & `predict_proba` sum = `1,0`): `ENS-SV-4M` (`14,64 MB`, Primary Champion), `HYB-XGBLAY-LR` (`0,11 MB`), `TUN-SVC` (`3,60 MB`), `TUN-SVC-RBF` (`6,41 MB`), `TC-RFE100-LR` (`0,03 MB`), dan `EXP-A03` (`0,05 MB`). Untuk `scikit-learn 1.10.0`, urutan MRO estimator kustom di `src/modeling.py` diperbaiki ke `(ClassifierMixin, BaseEstimator)`, dan kalibrasi Platt pada `SVC` memakai inner `StratifiedGroupKFold(4)` berbasis `subject_id`.

---

## 13. Hyperparameter Tuning

Dilaksanakan dengan Optuna TPE (`seed=42`, `MedianPruner`, `82` trial, `21` pruned) + eksperimen Track C & ensemble di `06_hyperparameter_tuning.ipynb` (`reports/HYPERPARAMETER_TUNING_REPORT.md`):
- **Diagnosa `LAYING → STANDING` (`EXP-A03`):** **29/29** error berasal dari `subject 16` (`18/70`) dan `subject 28` (`11/80`); 19 subjek lain `0/1.257`. Melonggarkan `alpha = 1/C` memangkas `L→St` (`29 → 11–12`) tetapi menurunkan `SIT` Recall dan Macro F1.
- **Model tunggal tuned:** `SVC (linear, C=0,0946)` **`93,79 ± 3,83%`** (mengalahkan `SVC RBF` `93,33%`), `XGBoost` **`93,78 ± 4,05%`** (`max_depth=3`, `colsample=0,270`, `+1,62 pp`), `LogReg` `93,58 ± 3,69%` (`alpha=1,601`), `ExtraTrees` `92,01 ± 3,20%` (`−0,21 pp`), `RandomForest` `91,96 ± 3,55%` (`+1,75 pp`).
- **Komplementaritas & Track C:** **`#1 ENS-SV-4M`** **`94,35 ± 3,72%`** (`Δ = +0,824 pp` vs `EXP-A03`, CI95 `[+0,253, +1,505]`, `16/21`, `r_rb=0,737`, `p_raw=0,00485`, `p_holm=0,0824` atas 23 uji); `#2 ENS-SV-3M` `94,28%`; **`#3 HYB-XGBLAY-LR`** `94,19 ± 3,62%` (**`SIT_R 92,47%`**, **`LAY F1 0,9986`**, `L→St=0`); **`#7 TC-RFE100-LR`** `93,97 ± 3,26%` (`S→St=89`, 4 fitur `__idx`). `PCA(0,95/0,99)` dan seluruh ablasi sensor turun signifikan (`p_holm ≤ 0,0387`; membuang gyro menjatuhkan `SIT_R` ke `82,11%`, hanya gyro menjatuhkan `LAY F1` ke `0,6612`).

---

## 14. Final Evaluation

Evaluasi *single-shot* pada **official test set (`2.947`, `9` subjek *disjoint*)** tanpa retuning (`08_final_evaluation.ipynb`, `reports/FINAL_EVALUATION_REPORT.md`):
- **`ENS-SV-4M` (`final_model.joblib`, Primary Champion):** **Accuracy `96,54%` (`2.845/2.947`)**, **Macro F1 `96,52%`**, Balanced Acc `96,44%`, Cohen's κ **`0,9584`**, Macro OvR ROC-AUC **`0,9989`**, Per-Subject (`n=9`) Macro F1 **`96,24 ± 3,58%`** (`89,63%` – `100,00%`), `LAYING` F1 **`0,9991`** (`537/537`, `0` `L→St`). Mengungguli *official test* Anguita et al. (2013) (`96,37%`, `2.840/2.947`).
- **Co-candidates:** `HYB-XGBLAY-LR` (`96,17%` Acc / `96,17%` MF1 / `LAYING 100%` FP=0 FN=0 / `0,11 MB`), `TUN-SVC` (`96,17%` / `96,15%`), `TUN-SVC-RBF` (`94,94%` / `94,92%`), `TC-RFE100-LR` (`95,55%` / `95,57%`, `0,03 MB`, 100 fitur), `EXP-A03` (`95,49%` / `95,46%`, `4` `L→St` seluruhnya pada `subject 10`).
- **Latensi vs `stride = 1.280 ms`:** `ENS-SV-4M` `0,270 ms/win` (`0,021%`), `HYB-XGBLAY-LR` `0,046 ms/win` (`0,0036%`), `TC-RFE100-LR` `0,007 ms/win` (`0,0005%`). *(Belum mencakup biaya ekstraksi fitur dan bukan pengujian perangkat mobile.)*

---

## 15. Confusion Matrix Analysis

Pada `ENS-SV-4M` (`final_confusion_matrix.png`, `final_confusion_matrix_comparison.png`):
- Total kesalahan `102/2.947`: **`LAYING` 0 FN (`537/537`)**, `WALKING` 2 FN (`494/496`), `W_UP` 16 FN (`455/471`), `W_DOWN` 19 FN (`401/420`), `STANDING` 13 FN (`519/532`), **`SITTING` 52 FN (`439/491`)**.
- Bocor lintas *Static ↔ Dynamic* hanya **`2`** sampel (`SITTING → W_UP`).
- `HYB-XGBLAY-LR` menyempurnakan `LAYING` (`537/537`, 0 FP) dan `W_DOWN` (`97,4%`), tetapi `W_UP → WALK` lebih tinggi (`29` vs `14`), sehingga `ENS-SV-4M` memberi keseimbangan total terbaik (`102` vs `113` vs `133` pada `EXP-A03`).
- Pola `LAYING → STANDING` terkonsentrasi pada sedikit subjek terkonfirmasi kembali di *test set*: `EXP-A03` mencatat `4/4` `L→St` hanya di `subject 10`, dan **seluruh 5 model tuned/hybrid/RFE menekannya menjadi `0`**.

---

## 16. Sitting-Specific Evaluation

Pada kelas `SITTING` (`n = 491` test):
- **`ENS-SV-4M`:** TP `439`, **Precision `97,12%`** (`FP = 13`, seluruhnya dari `STANDING`), **Recall `89,41%`** (`FN = 52`: `49→STANDING`, `1→LAYING`, `2→W_UP`), **F1 `93,11%`**. Mengungguli Recall `SITTING` Anguita et al. (2013) (`87,98%`, `432/491`).
- **Variasi antar-subjek signifikan:** Recall `SITTING` `ENS-SV-4M` berkisar `62,96%` (`subject 10`, `20` `S→St`) hingga `100,00%` (`subject 13` dan `24`).
- **Dampak pada reminder:** *False positive* rendah (`0,53%` dari non-sitting) meminimalkan *false alarm* (bantuan smoothing `3/5`); sebaliknya *false negative* tinggi pada subjek tertentu (seperti `subject 10`) berisiko menunda akumulasi timer atau me-reset prematur bila berlangsung melebihi `T_reset = 60 s`.

---

## 17. Interpretability

Analisis post-hoc tanpa `shap` (`final_interpretability.png`):
- **Global (`permutation_importance` komponen `LogReg` `ENS-SV-4M`, Macro F1):** Fitur teratas berasal dari dinamika *gyroscope/jerk* dan entropi (`tBodyGyroJerk-entropy()-Y` `0,51 pp`, `tBodyAccJerk-entropy()-Z` `0,47 pp`, `tBodyGyroMag-iqr()` `0,47 pp`, `tBodyGyroMag-min()` `0,42 pp`, `fBodyGyro-entropy()-Y` `0,40 pp`).
- **`SITTING vs STANDING` (`HYB-XGBLAY-LR` Stage-2b `|coef|`):** Kombinasi *gyroscope* (`tBodyGyroJerk-entropy()-X` `2,776`, `arCoeff()-X,2` `1,416`, `iqr()-X` `1,404`) dan vektor **gravitasi sumbu Y** (`tGravityAcc-mean/min/max()-Y` `1,115–1,138`, `angle(Y,gravityMean)` `1,104`).
- **Peringatan multikolinearitas (`8.206` pasangan `|r| ≥ 0,90`):** `tBodyGyroJerk-entropy()-X` (`33` tetangga) memiliki `pi = −3,89 pp` pada `LogReg` 561-fitur namun `+9,12 pp` pada `TC-RFE100-LR` (*multicollinearity ghosting*), sehingga besaran importance tidak dapat ditafsirkan sebagai hubungan kausal.

---

## 18. Reminder System Validation

Modul `src/reminder.py` diisolasi penuh dari ML dan diuji via `tests/test_reminder.py` (`unittest`):
- **`10/10` unit test sintetis LULUS (`0,022 s`)**: akumulasi kontinu, transisi `WALKING`, *grace period* `STANDING` `60 s`, transisi `LAYING`, *smoothing* `3/5` atas *false sitting*, *trigger* tepat `>= 2.700 s`, *cooldown* `600 s`, pause gap `> 5 s` & reset `> 300 s`, anti hitung-ganda overlap 50% (`dt_eff` di-cap `1,28 s`), dan gate *confidence* opsional.
- **Trace baca-saja `subject 24` (`ENS-SV-4M`):** `381` window (`486,4 s`), `68` true / pred / smoothed `SITTING`, `max_accumulated_sitting_sec = 43,52 s` (`34 × 1,28 s`), `0` trigger 45 menit.
- **Disclaimer:** Ambang **45 menit** adalah parameter simulasi rekayasa (bukan rekomendasi medis).

---

## 19. Limitations

1. **Lingkungan laboratorium & durasi pendek:** UCI HAR berisi protokol lab ~7–8 menit/subjek (2 pengulangan) di pinggang; **tidak** membuktikan kinerja di lingkungan *free-living* maupun deteksi duduk kontinu 45 menit.
2. **Heterogenitas antar-subjek (`n = 9` test):** Varians `SITTING` Recall besar (`62,96%–100,00%`); 9 subjek test membatasi kekuatan kesimpulan statistik.
3. **Pra-normalisasi asli & multikolinearitas:** Rentang `[-1, 1]` sudah dihitung pembuat dataset asli sebelum split publik; 8.206 pasangan fitur `|r| ≥ 0,90` membatasi interpretabilitas koefisien tunggal.
4. **Daya uji statistik Tahap 7:** `ENS-SV-4M` mencapai `p_raw = 0,00485` (CI95 positif), tetapi `p_holm = 0,0824` pada koreksi ketat 23 uji simultan.
5. **Belum mencakup biaya pra-pemrosesan mobile & Track E:** Latensi `0,007–0,270 ms/window` belum termasuk komputasi filter Butterworth/FFT pada smartphone; `1D-CNN` raw signals belum diimplementasikan.

---

## 20. Conclusion

Penelitian ini berhasil membangun dan mengevaluasi secara *leak-free* *pipeline* klasifikasi enam aktivitas manusia berbasis *smartphone* pada UCI HAR v1.0. Penggabungan komplementer model linear/margin (kuat pada `SITTING vs STANDING` dan kelas dinamis) dengan *tree/boosting* (kuat pada `LAYING`) melalui **Primary Champion `ENS-SV-4M` (`SoftVote(LR+SVC+ET+XGB)`)** menghasilkan peningkatan konsisten dari CV (`94,35 ± 3,72%` Macro F1) ke *official test set* (**`96,54%` Accuracy, `96,52%` Macro F1, `89,41%` `SITTING` Recall, `100,0%` `LAYING` Recall, `0` `LAY→STD`**), melampaui *official test* Anguita et al. (2013) (`96,37%` Acc, `87,98%` `SITTING` Recall). Varian ringan `HYB-XGBLAY-LR` (`0,11 MB`, `96,17%` Macro F1) dan `TC-RFE100-LR` (`0,03 MB`, `95,57%` Macro F1) menawarkan alternatif efisiensi tinggi. Modul pengingat `src/reminder.py` terverifikasi aman dari hitung-ganda overlap 50% pada 10 skenario sintetis, dengan batas eksplisit bahwa ambang 45 menit merupakan simulasi rekayasa.

---

## 21. Future Work

1. Evaluasi pada dataset *free-living* berdurasi panjang (mis. HARTH v2.0 dengan protokol **`LOSO` / `subject-disjoint`** bebas kebocoran *overlap*) serta perbandingan penempatan sensor pinggang vs paha.
2. Implementasi terkontrol **Track E (`1D-CNN` / hybrid temporal raw signals `(128, 9)`)** dengan batasan augmentasi fisikal Tahap 3.5 pada perangkat keras GPU yang memadai.
3. Kalibrasi adaptif per-pengguna untuk menurunkan varians `SITTING` Recall pada pengguna mirip `subject 10`, `16`, dan `28`.
4. Optimasi *feature extraction* *on-device* dan pengujian konsumsi baterai/latensi riil apabila proyek diperluas ke ranah mobile.

---

## 22. References

1. Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. In *Proceedings of the 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013)*, Bruges, Belgium, pp. 437–442. i6doc.com, ISBN `978-2-87419-081-0`. *(File lokal: `papers/Anguita_2013.pdf`; DOI tidak tercantum di PDF.)*
2. Minarno, A. E., Kusuma, W. A., & Kurniawan, Y. A. (2021). *Human activity recognition for static and dynamic activity using convolutional neural network*. *TELKOMNIKA Telecommunication, Computing, Electronics and Control*, 19(6), 1857–1864. DOI: `10.12928/TELKOMNIKA.v19i6.20994`. *(File lokal: `papers/Minarno_2021.pdf`.)*
3. Prathama, A. H., Milliaan, J., & Ghandy (2026). *Hybrid Deep Learning Models for Free-Living Imbalanced Human Activity Recognition: Comparative Study*. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi)*, 10(2), 289–297. DOI: `10.29207/resti.v10i2.6936`. *(File lokal: `papers/Prathama_2026.pdf`.)*
