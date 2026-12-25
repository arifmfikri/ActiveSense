# ALGORITHM_RESEARCH.md — Kajian Algoritma, Hierarchical, Raw-Signal CNN & Ketersediaan Library

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 5 — Algorithm Research and Model Selection  
**Tanggal:** 25 Desember 2026  
**Status:** Kajian & perencanaan (belum ada instalasi paket baru, belum ada training, `X_test`/`y_test`/`subject_test` tetap terkunci).  
**Integrasi Keputusan Sebelumnya:** Sesuai `reports/AUGMENTATION_FEASIBILITY.md`, pipeline default fitur tabular 561 **tidak memakai** Random Oversampling maupun SMOTE (`class_weight='balanced'` hanya opsi sensitivitas kecil).

---

## 1. Evaluasi 13 Algoritma Kandidat untuk UCI HAR v1.0 (`7.352 × 561`, 21 Subjek)

Karakteristik kunci data latih dari Tahap 3–4 yang memandu evaluasi:
- Dimensi menengah-tinggi (`n = 7.352`, `p = 561`, rasio `n/p ≈ 13,1`).
- Multikolinearitas sangat tinggi (**8.206** pasangan `|r| ≥ 0,90`; PCA 95% = 100–102 PC).
- Kelas hampir seimbang (`IR = 1,427 : 1`), fitur sudah bounded `[-1, 1]`, 0 `NaN`/`Inf`.
- Tantangan utama: generalisasi lintas subjek (*subject-disjoint*) dan pemisahan **`SITTING` vs `STANDING`** (sudut centroid gravitasi hanya `20,87°`).

| Kategori | Algoritma | Scaling Wajib? | Kesesuaian pada UCI HAR (`561` fitur kolinear) | Kekuatan Utama | Keterbatasan Utama | Estimasi Biaya Latih (5-fold CPU, *asumsi*) | Status Library di `.venv` |
| --- | --- | :---: | --- | --- | --- | --- | --- |
| Baseline | **Dummy Classifier** (`most_frequent`) | Tidak | Batas bawah kewarasan | Transparan, membuktikan model belajar lebih dari tebakan mayoritas | Tidak memiliki daya prediktif nyata | `< 0,1 s` | Terpasang (`sklearn`) |
| Baseline | **Decision Tree** | Tidak | Rendah–Sedang | Sangat mudah diinterpretasikan; batas non-linear aksis-paralel | Variansi tinggi, rentan *overfitting* subjek, buruk pada batas diagonal fitur kolinear | `< 1–3 s` | Terpasang (`sklearn`) |
| Classical | **Logistic Regression** (L2) | **Ya** | **Sangat Tinggi** *(sudah 93,48% Macro F1 di 3.5)* | Regularisasi L2 menangani multikolinearitas baik; cepat; probabilitas terkalibrasi baik; koefisien dapat diinspeksi | Hanya batas keputusan linear (kecuali dengan kernel/fitur interaksi) | `~1–4 s` | Terpasang (`sklearn`) |
| Classical | **KNN** | **Ya** | Sedang *(cocok diuji dg PCA)* | Non-parametrik sederhana, menangkap klaster lokal | Sensitif *curse of dimensionality* (561 dim) dan fitur kolinear/bising; inferensi lambat (`O(N·p)`) | `~1–2 s` (fit instan, predict lambat) | Terpasang (`sklearn`) |
| Classical | **SVM RBF** (`SVC`) | **Ya** | **Sangat Tinggi** *(keluarga benchmark Anguita et al., 2013)* | Margin maksimum + kernel non-linear efektif pada `n≈7k, p=561` berkolinearitas tinggi; mendukung `probability=True` (Platt scaling internal) | Inferensi lebih lambat dari model linear; `probability=True` menambah biaya CV internal | `~15–90 s` (tanpa/dengan proba) | Terpasang (`sklearn`) |
| Ensemble | **Random Forest** | Tidak | Tinggi *(90,21% Macro F1 untuned di 3.5)* | Robust terhadap outlier/skala; non-linear; mudah paralelisasi | *Axis-aligned splits* kurang efisien pada batas diagonal `SITTING` vs `STANDING`; MDI bias ke fitur kolinear gravitasi | `~5–20 s` | Terpasang (`sklearn`) |
| Ensemble | **Extra Trees** | Tidak | Tinggi | Split acak menekan variansi & sering unggul dari RF pada fitur numerik kontinu rapat; lebih cepat | Tetap berbasis pohon aksis-paralel; bias sedikit lebih tinggi pada beberapa kasus | `~3–12 s` | Terpasang (`sklearn`) |
| Ensemble | **Gradient Boosting** (sklearn klasik `GBC`) | Tidak | Tinggi | Model aditif berurutan kuat pada interaksi non-linear | **Sangat lambat** pada `561` fitur × `6` kelas (membangun 6 pohon per iterasi secara sekuensial tanpa histogram) | `~2–10 mnt` | Terpasang (`sklearn`) |
| Ensemble | **XGBoost** (`XGBClassifier`) | Tidak | **Sangat Tinggi** | Regularisasi L1/L2, histogram `hist`, *subsample/colsample*, tangguh pada tabular multikelas. **Catatan API:** wajib mapping label `1..6 → 0..5` (`multi:softprob`) | Perlu instalasi eksternal (`53,16 MB` wheel); tanpa *nested split* berisiko *overfit* jika tuning agresif | `~20–90 s` | **Belum dipasang** (wheel `py3-none-win_amd64` kompatibel!) |
| *Alternatif* | *HistGradientBoosting* (`sklearn`) / *LightGBM* | Tidak | **Sangat Tinggi** | Histogram-based jauh lebih cepat dari `GBC` klasik pada `7.352 × 561`; `HGBC` bawaan `sklearn` (0 instalasi baru!) | `LGBM` butuh instalasi kecil (`1,30 MB`); tuning leaf-wise perlu hati-hati agar tidak *overfit* pada 21 subjek | `~10–40 s` | `HGBC`: Terpasang; `LGBM`: belum dipasang |
| Advanced | **Hierarchical Classification** | Tergantung base | Tinggi (hipotesis RQ2) | Memfokuskan kapasitas Stage 2a pada `SITTING`/`STANDING`/`LAYING` (terinspirasi Divide & Conquer Minarno et al., 2021) | Risiko propagasi error dari Stage 1 (lihat Bagian 2) | `~1–2× base model` | Implementasi modular `sklearn` |
| Advanced | **PCA-based Classification** | **Ya** | Tinggi utk LR/SVM/KNN | Memangkas 561 fitur kolinear → ~100 PC (95%) / ~177 PC (99%), mempercepat KNN/SVM dan menekan noise | Menurunkan interpretabilitas fitur fisik langsung; tidak selalu membantu model pohon | Lebih cepat dari 561 fitur | Terpasang (`sklearn`) |
| Advanced | **Voting Ensemble** (Soft Voting) | Per base | Tinggi | Menggabungkan bias induktif beragam (linear/SVM + pohon/boosting) dengan variansi lebih rendah | Tidak otomatis mengalahkan model tunggal terbaik; latensi = jumlah base model | `~jumlah base model` | Terpasang (`sklearn`) |
| Advanced | **1D-CNN Raw Signals** (`128 × 9`) | **Ya** (per kanal) | Sedang–Tinggi (RQ4 opsional) | Ekstraksi fitur temporal otomatis dari sinyal inersia mentah tanpa feature engineering manual | Membutuhkan PyTorch; risiko overfitting pada 21 subjek; tidak punya informasi statistik domain-frekuensi pra-ekstraksi secara eksplisit (lihat Bagian 3) | `~5–20 mnt` CPU / `~1–3 mnt` GPU (*asumsi*) | **Belum dipasang** |

---

## 2. Analisis Konseptual Klasifikasi Hierarkis Dua Tahap & Error Propagation

Terinspirasi secara konseptual dari *Divide and Conquer* (Minarno et al., 2021), namun diperbaiki dengan validasi **`StratifiedGroupKFold` *subject-disjoint*** (tidak meniru ambiguitas `validation data` Minarno):

```mermaid
flowchart TD
    X["Input Window (561 fitur)"] --> S1["Stage 1 (Binary Gate): STATIC vs DYNAMIC"]
    S1 -- "Prediksi: STATIC" --> S2A["Stage 2a (3-Class Static): SITTING / STANDING / LAYING"]
    S1 -- "Prediksi: DYNAMIC" --> S2B["Stage 2b (3-Class Dynamic): WALKING / UPSTAIRS / DOWNSTAIRS"]
    S2A --> Y["Output Akhir: 6 Kelas Aktivitas"]
    S2B --> Y
```

- **Kontrak Anti-Leakage:** Stage 1, 2a, dan 2b **seluruhnya di-fit per training fold**; Stage 2a hanya dilatih pada sampel berlabel asli *Static* (`{4,5,6}`) dan Stage 2b hanya pada *Dynamic* (`{1,2,3}`). Saat inferensi *validation/test*, **dilarang** memakai *oracle routing* — seluruh routing berasal dari prediksi Stage 1.
- **Rumus Analisis Error Propagation (Output Akhir 6 Kelas):**
  Untuk sampel aktual `SITTING` (`c=4 ∈ STATIC`):
  - **Hard routing:**
    $$P(\hat{y}=4 \mid y=4) = P(\hat{g}=\text{STATIC} \mid y=4) \cdot P(\hat{y}_{2a}=4 \mid \hat{g}=\text{STATIC}, y=4)$$
    Setiap kesalahan Stage 1 (`SITTING → DYNAMIC`, walaupun jarang karena separasi `PC1` sangat tegas di EDA) **menjadi error absolut tak terpulihkan** di output akhir.
  - **Soft probability chaining** (jika semua base model menghasilkan probabilitas terkalibrasi):
    $$P(\hat{y}=c \mid x) = P(g(c) \mid x) \cdot P_{2,g(c)}(c \mid x), \quad \hat{y} = \arg\max_{c \in \{1..6\}} P(c \mid x)$$
    Memungkinkan pemilihan kelas berdasarkan gabungan keyakinan kedua tahap.
- **Metrik Diagnostik Wajib:** laporkan secara terpisah (a) akurasi/F1 **Stage 1 gate**, (b) akurasi/F1 **oracle Stage 2a & 2b** (khusus diagnostik batas atas sub-model, **bukan** skor akhir!), dan (c) skor **end-to-end 6-kelas non-oracle**.

---

## 3. Evaluasi Kelayakan Raw Signal 1D-CNN (Merujuk Minarno et al., 2021)

### 3.1 Verifikasi Implementasi Minarno et al. (2021) & Input `128 × 9`
- Dari audit full text `papers/Minarno_2021.pdf` (hlm. 1861, 1863): model biner awal (`Table 3`, `Figure 6`) menggunakan **`input_shape (128, 9)`** — terverifikasi cocok dengan 9 kanal `Inertial Signals` UCI HAR (`body_acc_{x,y,z}`, `body_gyro_{x,y,z}`, `total_acc_{x,y,z}` × 128 langkah pada 50 Hz) — yaitu `Conv1D(32, k=3, ReLU) → Conv1D(32, k=3, ReLU) → Dropout(0.6) → MaxPooling1D(2) → Flatten → Dense(50, ReLU) → Dense(2, Softmax)`.
- **Penting — anti-overclaiming:** Jika Track E dieksekusi menggunakan **PyTorch**, kita **tidak boleh** mengklaim implementasi identik dengan Minarno et al. (2021) karena (1) format PyTorch *channels-first* `(N, 9, 128)`, (2) kami menggunakan evaluasi *subject-disjoint* 5-fold (bukan protokol `"validation data"` 2.947 sampel Minarno), (3) `Figure 6` Minarno tidak merinci arsitektur gabungan 6-kelas secara lengkap, dan (4) `Table 2` Minarno berbeda jumlah sampel dari UCI HAR v1.0.

### 3.2 Audit Kelayakan (Hardware, Waktu, Data, Manfaat, dan Batasan Augmentasi 3.5)

| Aspek | Penilaian Objektif |
| --- | --- |
| **Hardware lokal** | AMD Ryzen 7 7445HS (6C/12T), RAM 15,26 GB, **RTX 3050 Laptop (4 GB VRAM)**, ruang bebas drive **`B:` = 13,27 GB**. Cukup untuk 1D-CNN kecil (~50k–200k params), **tidak** butuh DDP. |
| **Disk & instalasi PyTorch** | PyPI `torch 2.16.0` default (`cp315-win_amd64`, **CPU wheel 126,03 MB**, terurai ±400–600 MB) **sangat aman** di `B:`. Build **CUDA** (~2,5–4 GB terurai, *estimasi*) terlalu membebani sisa ruang `B:` jika tidak benar-benar dibutuhkan. |
| **Waktu training (*estimasi*)** | 5 fold × ~40–60 epoch pada `5.824 × 9 × 128`: **~3–10 menit di CPU** untuk CNN ringan 2–3 blok konvolusi (batch 64). |
| **Kesesuaian data** | `7.352` window hanya berasal dari **21 subjek** latih (variasi subjek terbatas untuk deep learning end-to-end; sangat mudah menghafal karakteristik subjek latih bila tanpa dropout/regularisasi/early stopping *grouped*). |
| **Batasan augmentasi (dari Tahap 3.5)** | **Dilarang keras:** rotasi 3D bebas `≥ 15°` (membalik `18,1%–82,0%` centroid gravitasi `SITTING`), *scaling* agresif, dan *magnitude warping* besar pada `total_acc`. Jika uji ablasi augmentasi CNN kelak dijalankan, batasi hanya pada *time warping* ringan (`σ ≤ 0,10`) atau *jittering* sangat kecil (`σ ≤ 0,01 × ch_std`) di dalam training fold. |
| **Manfaat penelitian** | **Bernilai sebagai eksperimen opsional pembanding** (menjawab RQ4 apakah representasi sinyal mentah mengalahkan 561 fitur terrekayasa pada evaluasi *subject-disjoint* jujur), **namun tidak wajib** untuk mencapai tujuan inti apabila model tabular Track A–D sudah kuat. |
| **Keputusan** | Tetap berstatus **Optional Experiment (Track E)** — diputuskan setelah melihat hasil Track A–D pada Tahap 6–7, dengan opsi **PyTorch CPU wheel (`126,03 MB`)** agar aman bagi ruang disk `B:`. |

---

## 4. Audit Ketersediaan Wheel Python 3.15.3 (Windows `amd64`) — Tanpa Instalasi

Hasil pemeriksaan langsung JSON API PyPI per 25 Desember 2026:

| Library | Versi Terbaru | `requires_python` | Kompatibel Python 3.15.3? | Nama Wheel `win_amd64` / universal | Ukuran Unduh Wheel | Estimasi Risiko Ruang `B:` (`13,27 GB` bebas) | Rekomendasi |
| --- | --- | --- | :---: | --- | ---: | --- | --- |
| **`xgboost`** | `3.5.0` | `>=3.12` | **Ya** (`py3-none`) | `xgboost-3.5.0-py3-none-win_amd64.whl` | **53,16 MB** | Rendah (est. ±150–250 MB terurai) | **Direkomendasikan** untuk Tahap 6/7 (konfirmasi dulu) |
| **`lightgbm`** | `4.7.0` | `>=3.10` | **Ya** (`py3-none`) | `lightgbm-4.7.0-py3-none-win_amd64.whl` | **1,30 MB** | Sangat rendah | Opsional tambahan ringan (bandingkan vs HGBC/XGBoost) |
| **`catboost`** | `1.2.10` | *(kosong)* | **Tidak** (hanya s.d. `cp314`) | *(tidak ada `cp315`)* | `97,04 MB` (`cp314`) | Tidak kompatibel di 3.15 | **Tidak dipilih** di lingkungan Python 3.15.3 |
| **`optuna`** | `5.1.0` | `>=3.10` | **Ya** (`py3-none-any`) | `optuna-5.1.0-py3-none-any.whl` | **0,42 MB** | Sangat rendah | **Direkomendasikan** utk Tahap 7 tuning bila ingin BO |
| **`torch` (CPU PyPI)** | `2.16.0` | `>=3.11` | **Ya** (`cp315`) | `torch-2.16.0-cp315-cp315-win_amd64.whl` | **126,03 MB** | Rendah–Sedang (est. ±0,5–0,7 GB terurai) | Opsional hanya jika Track E diaktifkan |
| **`torch` (CUDA)** | *(index terpisah)* | — | *(belum dicek di index PyTorch)* | — | ±2–3 GB (*estimasi*) | **Tinggi** (ketat di `B:`) | **Tidak disarankan** di `B:` untuk dataset kecil ini |

*(Catatan teknis: tidak ada satu pun paket di atas yang dipasang pada Tahap 5.)*
