# EXPERIMENT_DESIGN.md — Desain Eksperimen Terkontrol

**Tahap:** Tahap 2 — Problem Definition and Methodology  
**Tanggal:** 25 Desember 2026  
**Status:** Desain terencana (belum ada eksperimen atau training yang dijalankan).

---

## 1. Arsitektur Lima Jalur Eksperimen (Tracks A–E)

Seluruh jalur eksperimen **wajib** menggunakan:
- Split training yang sama: `train` UCI HAR v1.0 (**7.352 window, 21 subjek**).
- Skema validasi yang sama: **`StratifiedGroupKFold(n_splits=5)`** dengan `groups=subject_id`.
- Random seed tetap: **`RANDOM_SEED = 42`** (diteruskan ke NumPy, scikit-learn, booster, dan PyTorch bila dipakai).
- Metrik identik: **Macro F1** (utama), Accuracy, Weighted F1, Macro Precision/Recall, per-class metrics, confusion matrix OOF, dan metrik khusus **`SITTING`**.
- **Official test set (2.947 window, 9 subjek)** dikunci hingga **Tahap 8** dan hanya dipakai untuk evaluasi akhir **satu model terpilih** (serta pembandingan akhir yang ketat tanpa tuning ulang).

```mermaid
flowchart TD
    D["UCI HAR Train (7.352 x 561 / 9x128, 21 Subjek)"] --> CV["StratifiedGroupKFold (5-Fold, groups=subject_id, seed=42)"]
    CV --> TA["Track A: Direct 6-Class Classification"]
    CV --> TB["Track B: Hierarchical (Static vs Dynamic -> Sub-kelas)"]
    CV --> TC["Track C: Feature Selection, PCA & Sensor Ablation"]
    CV --> TD["Track D: Ensemble Learning (Voting / Stacking OOF)"]
    CV --> TE["Track E (Opsional): Raw Signal 1D-CNN (9x128)"]

    TA --> CMP["Perbandingan Terkontrol di CV (Macro F1, SITTING F1/Recall, Std, Efisiensi)"]
    TB --> CMP
    TC --> CMP
    TD --> CMP
    TE --> CMP

    CMP --> SEL["Pilih Model Final Terbaik (Berdasarkan CV Saja)"]
    SEL --> TEST["Tahap 8: Evaluasi Tunggal Official Test Set (2.947, 9 Subjek)"]
    REM["Unit Test Reminder Logic (Data Sintetis Berlabel)"] -. "Terisolasi dari ML" .-> DONE["Laporan Final"]
    TEST --> DONE
```

---

## 2. Rincian Setiap Track Eksperimen

### Track A — Direct Six-Class Classification
- **Hipotesis kerja:** Model klasik kuat pada fitur terstruktur 561 dimensi (terutama *linear/kernel SVM* sesuai Anguita et al., 2013) mampu mencapai generalisasi tinggi pada protokol *subject-disjoint*, namun kemungkinan tetap mengalami kebingungan `SITTING ↔ STANDING`.
- **Ruang kandidat (dikunci secara final di Tahap 5–6):**
  - *Sanity baseline:* `DummyClassifier(strategy="most_frequent")` (batas bawah).
  - *Linear & Kernel:* `LogisticRegression` (L2, `StandardScaler` di `Pipeline`), `SVC(kernel="linear")` dan `SVC(kernel="rbf")` (`StandardScaler` di `Pipeline`).
  - *Distance-based:* `KNeighborsClassifier` (`StandardScaler` di `Pipeline`).
  - *Tree-based / Boosting:* `RandomForestClassifier`, `ExtraTreesClassifier`, `HistGradientBoostingClassifier` / `XGBoost` / `LightGBM` (tanpa scaling wajib, namun tetap dalam `Pipeline`).
  - *Tabular Neural (opsional ringan):* `MLPClassifier` (`StandardScaler` di `Pipeline`, `early_stopping` berbasis internal validation split atau tanpa bocor test).
- **Output utama:** Tabel benchmark baseline (Tahap 6) dan model terbaik Track A setelah tuning (Tahap 7).

### Track B — Hierarchical Classification (Static vs Dynamic)
Terinspirasi secara konseptual oleh *Divide and Conquer* (Minarno et al., 2021), namun diperbaiki secara metodologis dengan **validasi *subject-disjoint* bebas kebocoran** dan perbandingan *apple-to-apple* terhadap Track A.

- **Struktur 2 tingkat (3 classifier terpisah, seluruhnya di-fit per training fold):**
  1. **Level 1 (Binary Gate):** `DYNAMIC` (`{1, 2, 3}`) vs `STATIC` (`{4, 5, 6}`).
  2. **Level 2a (Static Sub-classifier, dilatih hanya pada data `STATIC` training fold):** `SITTING (4)` vs `STANDING (5)` vs `LAYING (6)`.
  3. **Level 2b (Dynamic Sub-classifier, dilatih hanya pada data `DYNAMIC` training fold):** `WALKING (1)` vs `WALKING_UPSTAIRS (2)` vs `WALKING_DOWNSTAIRS (3)`.
- **Varian inferensi (wajib tanpa *oracle routing* pada validation fold!):**
  - **B1 — Hard routing:** Level 1 memilih grup `STATIC`/`DYNAMIC`, lalu sampel diteruskan ke 2a atau 2b.
  - **B2 — Soft probability chaining:** Jika seluruh model mendukung probabilitas terkalibrasi, hitung:
    $$P(c \mid x) = P(\text{group}(c) \mid x) \cdot P(c \mid \text{group}(c), x)$$
    lalu ambil $\arg\max_c P(c \mid x)$.
- **Hipotesis kerja:** Memfokuskan kapasitas model 2a khusus pada perbedaan halus `SITTING` vs `STANDING` vs `LAYING` dapat mengurangi misklasifikasi kelas `SITTING` — namun berisiko menimbulkan propagasi error bila Level 1 salah.
- **Diagnostik wajib:** Akurasi Level 1 (*static/dynamic gate*), performa kondisional Level 2a & 2b (oracle sebagai diagnostik terpisah, **bukan** skor sistem akhir!), dan skor *end-to-end* non-oracle.

### Track C — Feature Selection, Dimensionality Reduction & Sensor Ablation
Seluruh selector dan reducer **wajib di-fit di dalam `Pipeline` pada tiap training fold**.

- **C1 — Feature Pruning / Selection:**
  - *Baseline kontrol:* seluruh **561** fitur yang telah didisambiguasi.
  - `VarianceThreshold` (membuang fitur konstan/hampir konstan jika ditemukan).
  - Seleksi univariat (`SelectKBest`, mis. `f_classif` / `mutual_info_classif` pada variasi `k` yang ditentukan setelah EDA).
  - Seleksi berbasis model (`SelectFromModel` dengan L1 Logistic Regression atau Tree importance) di dalam `Pipeline`.
- **C2 — Dimensionality Reduction:**
  - `PCA` (`StandardScaler → PCA(n_components=0.95 / 0.99) → Estimator`), difokuskan pada model yang sensitif terhadap multikolinearitas/dimensi (`SVC`, `LogisticRegression`, `KNN`).
- **C3 — Domain & Sensor Ablation Study** (menguji hipotesis Anguita et al., 2013 hlm. 441 tentang peran sensor terhadap `SITTING` vs `STANDING`):
  - Accelerometer-only vs Gyroscope-only vs Gabungan Accelerometer + Gyroscope.
  - Time-domain-only vs Frequency-domain-only vs Time + Frequency (+ `angle`).
- **Metrik tambahan:** Jumlah fitur akhir, selisih Macro F1 & `SITTING` Recall vs kontrol 561 fitur, serta perubahan waktu latih/inferensi.

### Track D — Ensemble Learning
Menggabungkan model beragam (*diverse inductive bias*) dengan tetap mencegah *meta-leakage*:

- **D1 — Soft Voting (`VotingClassifier`):** Kombinasi probabilitas dari 2–3 keluarga model terkuat pada Track A/C (mis. Linear/SVM + Tree Ensemble + Gradient Boosting), bobot seragam atau dicari strictly via nested/CV di dalam `train`.
- **D2 — Stacking (`StackingClassifier`):** Base learners beragam dengan `cv=StratifiedGroupKFold(...)` internal yang **berbasis `subject_id`** (hati-hati: pastikan splitter grup diteruskan dengan benar di scikit-learn pada Tahap 5–7) dan *meta-learner* sederhana ter-regularisasi (mis. `LogisticRegression`).
- **D3 — Hybrid Ensemble (opsional bila Track B kompetitif):** Menggabungkan prediksi probabilistik model terbaik Track A dan Track B2.
- **Aturan keputusan (*Parsimony Principle*):** Ensemble hanya dipilih sebagai model final jika peningkatannya atas model tunggal terbaik **konsisten lintas fold** (dan sepadan dengan tambahan kompleksitas/latensi).

### Track E — Raw Signal 1D-CNN (Eksperimen Opsional)
- **Status:** **Opsional** — keputusan eksekusi dibuat pada **Tahap 5** dengan mempertimbangkan:
  1. Ketersediaan ruang disk (drive `B:` bebas **13,8 GB**; PyTorch CUDA dapat memakan ~2,5–4 GB, sedangkan PyTorch CPU lebih ringkas namun tetap perlu dicek).
  2. Apakah performa tabular Tracks A–D sudah mencapai batas pada kelas `SITTING` atau memerlukan uji representasi *end-to-end* langsung dari sinyal inersia.
- **Desain teknis:**
  - **Input:** 9 kanal sinyal inersia mentah dari `Inertial Signals`, berbentuk `(N, 9, 128)` (*channels-first* PyTorch; ekuivalen dengan `(128, 9)` pada Minarno et al., 2021).
  - **Normalisasi:** Z-score per kanal di-fit **eksklusif pada training fold** dan diterapkan ke validation fold.
  - **Arsitektur kandidat ringan:** 1D-CNN 6-kelas langsung (dan opsional varian *Divide & Conquer* seperti Minarno et al. 2021, namun pada **protokol subject-disjoint 5-fold yang sama!**). Opsional: tambahkan lapisan residual atau BiLSTM/GRU ringan jika VRAM/CPU memadai.
  - **Rekayasa pelatihan:** Inisialisasi bobot eksplisit (`kaiming_normal_` untuk Conv/Linear ReLU), *gradient clipping* (`clip_grad_norm_`, `max_norm=1.0`), hindari operasi `inplace=True` yang merusak autograd, urutan `zero_grad() → backward() → step()`, monitoring norm gradien bila terjadi instabilitas, seed tetap (`torch.manual_seed` + determinisme bila didukung), dan simpan jumlah parameter (`#Params`) untuk perbandingan efisiensi.
  - **Bukan `DDP`:** Hanya 1 GPU (RTX 3050 4 GB VRAM); DDP tidak diperlukan.

---

## 3. Protokol Pelacakan & Registrasi Eksperimen

Setiap eksperimen yang kelak dijalankan wajib diberi ID unik (mis. `EXP-A01`, `EXP-B01`, dst.) dan menyimpan konfigurasi + hasil dalam format terstruktur (JSON/CSV):

```text
experiment_id, track, model_name, feature_set, preprocessing_pipeline,
hyperparameters, cv_scheme, random_seed,
cv_accuracy_mean, cv_accuracy_std,
cv_macro_f1_mean, cv_macro_f1_std,
cv_weighted_f1_mean, cv_weighted_f1_std,
cv_sitting_precision_oof, cv_sitting_recall_oof, cv_sitting_f1_oof,
cv_sitting_to_standing_count, cv_standing_to_sitting_count,
fit_time_sec, predict_time_sec, artifact_path, notes_change_vs_prev
```

*(Tidak ada nilai diisi sebelum eksperimen benar-benar dijalankan — seluruh angka dikosongkan/ditunda hingga Tahap 6–8.)*

---

## 4. Kriteria Pemilihan Model Final (Sebelum Membuka Official Test Set)

Urutan prioritas keputusan berbasis **CV (5-fold `StratifiedGroupKFold`)**:
1. **Macro F1** tertinggi dan stabil (std rendah antar-fold).
2. **Recall & F1 kelas `SITTING`** tinggi (minim salah ke `STANDING`/`LAYING`, sekaligus precision `SITTING` tetap sehat).
3. Tidak ada indikasi *overfitting* besar (selisih train vs val wajar) maupun kebocoran.
4. Kompleksitas/waktu inferensi wajar (bila selisih Macro F1 tidak berarti / tumpang tindih noise antar-fold, pilih model yang lebih sederhana dan mudah diinterpretasikan).

---

## 5. Matriks Rencana Pengujian Unit Reminder Logic (Data Sintetis Pengujian)

*(Wajib diberi label eksplisit sebagai **data sintetis pengujian**, **bukan** hasil penelitian dataset UCI HAR.)*

| Kasus Uji | Skenario Sintetis (`stride = 1,28 s`, `T_sit = 2.700 s`, `T_reset = 60 s`, `T_cooldown = 600 s`) | Perilaku yang Diharapkan |
| --- | --- | --- |
| **T1 — Normal sitting** | Prediksi `SITTING` kontinu sampai 2.700 detik | Tidak trigger pada `< 2.700 s`; trigger tepat saat `>= 2.700 s`. |
| **T2 — Boundary check** | `2.699 s` vs `2.700 s` | Memastikan tidak ada *off-by-one* maupun hitung-ganda `2,56 s`. |
| **T3 — False sitting spike** | `WALKING` dengan sisipan 1–2 window `SITTING` palsu | Diredam oleh *smoothing*; state tetap `IDLE_ACTIVE`, `D_sit = 0`. |
| **T4 — Brief misclassification during sitting** | Duduk 44 menit, 1–3 window salah `STANDING` (< `T_reset`), lalu `SITTING` lagi | Timer **tidak** ter-reset ke 0; tetap melanjutkan hingga 45 menit. |
| **T5 — Genuine activity reset** | Duduk 30 menit, lalu `WALKING` terkonfirmasi ≥ 60 detik | Timer di-reset ke `0`. |
| **T6 — Cooldown suppression** | Setelah trigger pada menit 45, tetap `SITTING` selama 10 menit | Tidak ada trigger ganda selama cooldown; baru boleh trigger lagi setelah cooldown berakhir. |
| **T7 — Missing prediction (short gap)** | Duduk 20 menit, gap data 30 detik (`T_max_gap < 30 s < T_gap_reset`), lanjut duduk | Timer **dibekukan** selama gap (tidak naik +30 s), lalu dilanjutkan kembali. |
| **T8 — Missing prediction (long gap)** | Duduk 20 menit, gap data 10 menit (`> T_gap_reset`), lanjut duduk | Timer di-reset ke `0` karena konteks tidak lagi valid. |
| **T9 — Low-confidence prediction** | Aliran `SITTING` dengan `p < conf_min` (bila fitur confidence diaktifkan) | Tidak menaikkan timer secara keliru sebagai duduk terkonfirmasi. |
