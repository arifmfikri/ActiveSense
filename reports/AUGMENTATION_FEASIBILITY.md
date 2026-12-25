# AUGMENTATION_FEASIBILITY.md — Studi Kelayakan Data Augmentation (UCI HAR v1.0)

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 3.5 — Data Augmentation Feasibility Study  
**Tanggal:** 25 Desember 2026  
**Sumber Bukti:** `notebooks/04b_augmentation_feasibility.ipynb` (**0 error**), `outputs/tables/aug_*.csv`, `outputs/figures/15–17_*.png`  
**Status Anti-Leakage:** `X_test`, `y_test`, dan `subject_test` **tidak dimuat sama sekali**. Menggunakan `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` dari `src/validation.py` tanpa mengubah `src/preprocessing.py` maupun `src/validation.py`. Seluruh `StandardScaler`, oversampling, dan SMOTE dijalankan **hanya di dalam training fold**.

---

## 1. Keputusan Eksekutif (Rekomendasi)

> **Rekomendasi utama: TIDAK menggunakan data augmentation (Random Oversampling maupun SMOTE) sebagai pipeline default untuk eksperimen fitur tabular 561 pada Tahap 5–8.**

Alasan empiris & metodologis:
1. **Ketidakseimbangan kelas sangat ringan:** *Imbalance Ratio* (`max/min`) training set hanya **`1,427 : 1`** (`LAYING 1.407` vs `WALKING_DOWNSTAIRS 986`), dengan *normalized Shannon entropy* **`0,9956`**. **`SITTING` (`1.286`, 17,49%) bukan kelas minoritas.**
2. **Tidak ada peningkatan konsisten lintas model maupun signifikan secara statistik:** Pada `LogisticRegression`, `B_RandomOS` memberi selisih kecil (`+0,158 pp` Macro F1, `4/5` fold, Wilcoxon `p = 0,1875`, kalah jauh terhadap std antar-subjek `±3,84 pp`). Pada `RandomForest`, **seluruh teknik resampling/SMOTE menurunkan Macro F1 dan menurunkan `SITTING` Recall di `0/5` fold.**
3. **Risiko kerusakan label pada augmentasi sinyal mentah:** Audit fisikal `(7.352, 128, 9)` membuktikan sudut centroid gravitasi `SITTING vs STANDING` hanya **`20,87°`**. Rotasi 3D acak `15°` membalikkan orientasi gravitasi **`18,14%`** window `SITTING` mendekati `STANDING`/`LAYING`, rotasi `45°` membalik **`49,52%`**, dan rotasi `90°` membalik **`81,96%`**.

---

## 2. Audit Ketidakseimbangan Kelas (`aug_class_imbalance_audit.csv`)

| ID | Kelas | Jumlah Train | % Train | Gap ke Mayoritas | % Tambahan Jika Diseimbangkan |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `WALKING` | 1.226 | 16,68% | +181 | +14,76% |
| 2 | `WALKING_UPSTAIRS` | 1.073 | 14,59% | +334 | +31,13% |
| 3 | `WALKING_DOWNSTAIRS` | 986 | 13,41% | +421 | +42,70% |
| 4 | **`SITTING`** | **1.286** | **17,49%** | **+121** | **+9,41%** |
| 5 | `STANDING` | 1.374 | 18,69% | +33 | +2,40% |
| 6 | `LAYING` | 1.407 | 19,14% | 0 | 0,00% |

- Total tambahan untuk menyamakan seluruh kelas di full train: `1.090` baris (`+14,83%`).
- *Imbalance Ratio* pada 5 training fold: `[1,415; 1,474; 1,416; 1,434; 1,397]`.
- *Catatan perbandingan lintas dataset:* Tidak seperti HARTH v2.0 (Prathama et al., 2026) yang sangat timpang (`3.652 : 1`), UCI HAR v1.0 pada dasarnya **hampir seimbang**.
- *Catatan dependency:* `imbalanced-learn 0.14.2` (`py3-none-any`, `>=3.10`) tersedia di PyPI, namun studi ini memakai implementasi `numpy` + `sklearn.neighbors.NearestNeighbors` murni agar bebas risiko konflik pin `scikit-learn 1.10.0` dan mendukung pengujian varian **SMOTE Within-Subject**.

---

## 3. Hasil Perbandingan Baseline vs Resampling/SMOTE (5-Fold `StratifiedGroupKFold`)

> Seluruh skor di bawah adalah **CV validation score** (`train` only, 21 subjek, 5 fold subject-disjoint), **bukan** test score.

### 3.1 Ringkasan Kinerja (`aug_cv_summary.csv`)

| Model | Strategi | Macro F1 Mean ± Std | Balanced Acc Mean ± Std | `SITTING` Recall Mean ± Std | `SITTING` Prec (OOF) | `SITTING` F1 (OOF) | OOF `SIT→STD` / `STD→SIT` |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `LogReg` | **`A_Baseline`** | `93,48% ± 3,84%` | `93,45% ± 3,92%` | `91,54% ± 6,01%` | `90,59%` | `90,98%` | `100` / `114` |
| `LogReg` | `A2_ClassWeight` | `93,51% ± 3,77%` | `93,49% ± 3,84%` | `91,70% ± 5,71%` | `90,61%` | `91,06%` | `98` / `115` |
| `LogReg` | `B_RandomOS` | `93,64% ± 3,79%` | `93,61% ± 3,87%` | `91,93% ± 5,43%` | `90,91%` | `91,33%` | `95` / `111` |
| `LogReg` | `C1_SMOTE_Global` | `93,51% ± 3,72%` | `93,49% ± 3,79%` | `91,47% ± 5,70%` | `90,59%` | `90,94%` | `99` / `115` |
| `LogReg` | `C2_SMOTE_WithinSubj` | `93,54% ± 3,86%` | `93,52% ± 3,94%` | `91,60% ± 5,46%` | `90,67%` | `91,06%` | `99` / `114` |
| `RandomForest` | **`A_Baseline`** | `90,21% ± 6,07%` | `90,34% ± 6,05%` | `89,49% ± 9,52%` | `86,86%` | `88,12%` | `120` / `173` |
| `RandomForest` | `A2_ClassWeight` | `90,29% ± 5,95%` | `90,39% ± 5,97%` | `89,38% ± 9,35%` | `87,05%` | `88,18%` | `121` / `168` |
| `RandomForest` | `B_RandomOS` | `90,11% ± 5,97%` | `90,23% ± 5,97%` | `89,10% ± 9,53%` | `87,07%` | `88,04%` | `125` / `169` |
| `RandomForest` | `C1_SMOTE_Global` | `90,17% ± 5,63%` | `90,26% ± 5,69%` | `89,21% ± 9,85%` | `87,28%` | `88,19%` | `124` / `166` |
| `RandomForest` | `C2_SMOTE_WithinSubj` | `90,08% ± 5,85%` | `90,20% ± 5,86%` | `89,26% ± 9,99%` | `87,09%` | `88,13%` | `123` / `169` |

*(Catatan: Kombinasi konveks SMOTE unscaled menghasilkan `0` entri di luar `[-1, 1]`, namun secara fisikal interpolasi linear antar 561 fitur non-aditif seperti `entropy`, `arCoeff`, `correlation`, dan `bandsEnergy` tidak menjamin window sensor fisik yang valid. Detail per-kelas & confusion matrix lengkap tersedia di `aug_per_class_metrics_oof.csv` dan `aug_confusion_matrices_oof.csv`.)*

### 3.2 Selisih Berpasangan vs `A_Baseline` (`aug_paired_deltas_vs_baseline.csv`)

| Model | Strategi | Δ Macro F1 (pp) | Fold Naik | Wilcoxon *p* (`n=5`)* | Δ Bal. Acc (pp) | Δ `SITTING` Recall (pp) | Fold `SIT` Naik |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogReg` | `A2_ClassWeight` | +0,025 | 3/5 | 0,6250 | +0,035 | +0,154 | 1/5 |
| `LogReg` | `B_RandomOS` | +0,158 | 4/5 | 0,1875 | +0,161 | +0,383 | 2/5 |
| `LogReg` | `C1_SMOTE_Global` | +0,030 | 3/5 | 0,6250 | +0,038 | -0,074 | 1/5 |
| `LogReg` | `C2_SMOTE_WithinSubj` | +0,060 | 2/5 | 0,6250 | +0,066 | +0,056 | 1/5 |
| `RandomForest` | `A2_ClassWeight` | +0,078 | 3/5 | 0,8125 | +0,057 | -0,106 | 1/5 |
| `RandomForest` | `B_RandomOS` | -0,103 | 2/5 | 0,4375 | -0,108 | -0,387 | **0/5** |
| `RandomForest` | `C1_SMOTE_Global` | -0,046 | 2/5 | 1,0000 | -0,074 | -0,282 | **0/5** |
| `RandomForest` | `C2_SMOTE_WithinSubj` | -0,135 | 1/5 | 0,4375 | -0,133 | -0,232 | **0/5** |

*(\*Pada uji eksak Wilcoxon `n=5` fold, nilai *p* dua sisi terkecil yang mungkin adalah `0,0625`; jadi seluruh hasil di atas juga dilihat dari besaran efek dan konsistensi arah lintas fold & model.)*

**Observasi tambahan:** Pada 5-fold `StratifiedGroupKFold`, `LogisticRegression` (dengan `StandardScaler`) memperoleh Macro F1 `+3,27 pp` lebih tinggi dan deviasi standar lebih rendah daripada `RandomForest` default (`±3,84%` vs `±6,07%`), meski keduanya masih menyimpan ~95–125 error `SITTING → STANDING`.

---

## 4. Kelayakan Augmentasi Raw Inertial Signals (`7.352 × 128 × 9`)

### 4.1 Basis Fisika Postur Statis (`train` only, `aug_gravity_centroid_angles.csv`)
- Norma vektor gravitasi rata-rata `||g||`: `SITTING 1,0208 ± 0,0084 g`, `STANDING 1,0326 ± 0,0041 g`, `LAYING 1,0066 ± 0,0102 g`, `WALKING 1,0303 ± 0,0114 g`.
- Variansi `body_acc_x` saat statis sangat kecil: `SITTING 0,0152 g`, `STANDING 0,0105 g` (dibanding `WALKING 0,2289 g`).
- **Sudut 3D antar centroid gravitasi:**
  - **`SITTING vs STANDING` = `20,87°`** *(sangat sempit!)*
  - `SITTING vs LAYING` = `72,81°`
  - `STANDING vs LAYING` = `93,43°`

### 4.2 Evaluasi Lima Transformasi (`aug_raw_signal_feasibility_metrics.csv`, `15_raw_signal_augmentation_effects.png`)

| Transformasi | Metrik Terukur | Nilai | Penilaian Kelayakan & Risiko Label |
| --- | --- | ---: | --- |
| **Jittering** (`σ=0,02 * ch_std`) | `noise_std / SITTING body_acc_x std` | **0,26** | **Sedang** — noise sudah ~26% sinyal tubuh duduk; bila dipakai di Track E, uji `σ ≤ 0,01`. |
| **Jittering** (`σ=0,05 * ch_std`) | `noise_std / SITTING body_acc_x std` | **0,64** | **Tinggi** — berisiko menenggelamkan sinyal mikro postur statis. |
| **Scaling** (`σ=0,05` / `0,10`) | `mean |Δ||g||| (g)` | **0,0359 g / 0,0701 g** | **Sedang–Tinggi** — merusak invarian fisika `||g|| ≈ 1 g` (std alami `SITTING` hanya `0,0084 g`). |
| **3D Rotation (`5°`)** | `SITTING` balik centroid ke `STD`/`LAY` | **7,26%** | **Rendah–Sedang** — masih dapat membalik label sampel dekat batas. |
| **3D Rotation (`15°`)** | `SITTING` balik centroid ke `STD`/`LAY` | **18,14%** | **Tinggi** — merusak hampir 1 dari 5 label `SITTING`. |
| **3D Rotation (`45°`)** | `SITTING` balik centroid ke `STD`/`LAY` | **49,52%** | **Sangat Tinggi** — merusak separuh label `SITTING`. |
| **3D Rotation (`90°`)** | `SITTING` balik centroid ke `STD`/`LAY` | **81,96%** | **Sangat Tinggi (DILARANG)** — merusak orientasi tubuh. |
| **Magnitude Warping** (`σ=0,15`) | `mean |Δ||g||| (g)` | **0,0517 g** | **Sedang** — mendistorsi `1 g` pada `total_acc` statis; lebih masuk akal hanya untuk `body_acc`/dinamis. |
| **Time Warping** (`σ=0,15`) | `mean |Δ peak freq| WALKING` | **0,1784 Hz** | **Rendah–Sedang** — kandidat paling aman untuk uji ablasi terbatas di Track E (`σ ≤ 0,10`) bila tetap menjaga rentang kadens berjalan. |

---

## 5. Kesimpulan Akhir
- **Tabular 561 fitur (Tracks A–D):** Gunakan **`A_Baseline` tanpa augmentasi**. Jangan gunakan SMOTE atau Random Oversampling secara default. `class_weight='balanced'` (non-sintetis) cukup disimpan sebagai opsi sensitivitas kecil saat tuning Tahap 7.
- **Raw signals `128 × 9` (Track E opsional):** **Larang** rotasi 3D bebas (`≥15°`), serta hindari scaling/magnitude-warping tak terkontrol pada `total_acc`. Hanya izinkan *jittering* sangat ringan (`≤0,01×std`) atau *time warping* ringan (`σ ≤ 0,10`) bila dievaluasi sebagai ablasi terkontrol di CV.
