# MODEL_SELECTION_PLAN.md — Rencana Seleksi Model, Metrik & Uji Statistik

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 5 — Algorithm Research and Model Selection  
**Tanggal:** 25 Desember 2026  
**Catatan Anti-Leakage:** Seluruh pemilihan kandidat dilakukan berdasarkan karakteristik data `train`, studi kelayakan 3.5, literatur, dan audit API/wheel — **`X_test`, `y_test`, dan `subject_test` tetap terkunci.**

---

## 1. Pemilihan Model per Tier (8 Model Baseline Terpilih)

Memilih **8 model baseline** yang mencakup seluruh keluarga algoritma utama secara seimbang untuk **Tahap 6 (Baseline Benchmarking)** — **7 model** sudah tersedia langsung di `scikit-learn 1.10.0` tanpa instalasi baru, dan **1 slot boosting cepat** (`HistGradientBoostingClassifier` sebagai baseline bawaan; `XGBoost 3.5.0` ditambahkan bila instalasi `53,16 MB` disetujui pengguna):

### A. Baseline Candidates (2 model)
1. **`DummyClassifier(strategy="most_frequent")`** — batas bawah objektif (hanya memprediksi kelas mayoritas `LAYING`).
2. **`DecisionTreeClassifier(random_state=42)`** — pohon tunggal interpretatif untuk mengukur lompatan stabilitas dari pohon tunggal ke ensemble.

### B. Main Candidates (6 model — melengkapi 8 baseline benchmark)
3. **`LogisticRegression(max_iter=1000, random_state=42)`** (`StandardScaler` di `Pipeline`) — kandidat linear ter-regularisasi kuat (terbukti `93,48%` Macro F1 di Tahap 3.5), cepat, probabilitas terkalibrasi baik, koefisien dapat diinspeksi.
4. **`KNeighborsClassifier(n_neighbors=5)`** (`StandardScaler` di `Pipeline`) — pembanding *instance-based* non-parametrik untuk melihat efek dimensi tinggi (dan efek reduksi PCA di Track C).
5. **`SVC(kernel="rbf", probability=True, random_state=42)`** (`StandardScaler` di `Pipeline`) — keluarga benchmark utama **Anguita et al. (2013)** untuk pemisahan non-linear margin maksimum. *(Catatan: `SVC(kernel="linear")` dipertimbangkan di Tahap 7 untuk membandingkan batas linear vs RBF.)*
6. **`RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`** (unscaled) — ensemble bagging acuan.
7. **`ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1)`** (unscaled) — ensemble split acak untuk menekan variansi pohon pada fitur kontinu rapat.
8. **`HistGradientBoostingClassifier(random_state=42)`** (unscaled, bawaan `sklearn`) — baseline *gradient boosting* berbasis histogram yang cepat dan hemat memori (menggantikan `GradientBoostingClassifier` klasik yang jauh lebih lambat pada `561 fitur × 6 kelas`).

*(Catatan `XGBoost 3.5.0` & `LightGBM 4.7.0`: keduanya **kompatibel Python 3.15.3**; diusulkan untuk diinstal pada awal Tahap 6/7 apabila pengguna menyetujui, dengan encoding label `0..5` khusus XGBoost. `CatBoost 1.2.10` **dikesampingkan** karena belum ada wheel `cp315`.)*

### C. Advanced Candidates (Tahap 7)
- **Hierarchical 2-Stage Classifier** (`Static vs Dynamic` → `Static 3-class` / `Dynamic 3-class`) memakai 2 base model terkuat dari Tahap 6; menguji *hard routing* vs *soft probability chaining* serta analisis *error propagation*.
- **PCA-based & Feature-Selected Pipelines** (`StandardScaler → PCA(0.95/0.99)`, `CorrelationPruner(0.95)`, `RFE-100`, dan **sensor ablation**: `acc_body`, `acc_gravity`, `gyroscope`, gabungan) di dalam `Pipeline`.
- **Soft `VotingClassifier`** (menggabungkan 3 keluarga paling beragam dari Tahap 6: mis. Linear/SVM + ExtraTrees/RF + Boosting/XGBoost). `StackingClassifier` hanya opsional karena membutuhkan nested `cv=StratifiedGroupKFold` dan `enable_metadata_routing=True` atau OOF manual agar `groups=subject_id` tidak bocor (catatan API: `StackingClassifier(cv=int)` default memakai `StratifiedKFold`, **bukan** grouped!).
- **`XGBClassifier` / `LGBMClassifier`** (jika diinstal setelah persetujuan pengguna) & tuning dengan **`Optuna 5.1.0`** (`0,42 MB`) atau `RandomizedSearchCV` dengan *inner* `StratifiedGroupKFold`.

### D. Optional Experiments (Bersyarat)
- **Track E — Raw Signal `1D-CNN` `(N, 9, 128)`** dengan PyTorch CPU (`torch 2.16.0`, wheel `126,03 MB`): dijalankan **hanya jika** disetujui pengguna setelah melihat hasil Track A–D. Wajib memakai *subject-disjoint* 5-fold yang sama dan mematuhi larangan augmentasi dari Tahap 3.5.
- **Ablasi ringan `class_weight='balanced'`** (non-sintetis, tanpa ROS/SMOTE) pada top-2 model bila recall `WALKING_DOWNSTAIRS` atau `SITTING` tertinggal.
- **`GradientBoostingClassifier` klasik** hanya jika benar-benar dibutuhkan sebagai pembanding buku teks (prioritas rendah karena lambat).

---

## 2. Daftar Lengkap Metrik Evaluasi Wajib (Tahap 6–8)

Seluruh metrik dihitung dari **prediksi Out-Of-Fold (OOF)** maupun **mean ± std lintas 5 fold** (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`), terpisah tegas dari evaluasi **official test set** di Tahap 8:

1. **Accuracy** (keseluruhan, untuk referensi historis Anguita et al., 2013).
2. **Macro F1** *(metrik seleksi utama)*.
3. **Macro Precision** & **Macro Recall**.
4. **Balanced Accuracy**.
5. **Per-class Precision, Recall, F1-score** (keenam kelas).
6. **`SITTING` Recall** *(dan `SITTING` Precision, F1, `SIT → STD`, `STD → SIT`, `SIT → LAY`)* — prioritas keamanan komponen reminder.
7. **Confusion matrix** (jumlah absolut + normalisasi baris).
8. **Training time** (total & per fold, detik) dan **Inference time** (per batch & ms/window, untuk menilai *trade-off* efisiensi).

---

## 3. Rencana Uji Statistik (Mengatasi Keterbatasan `n = 5` Fold)

Pada Tahap 3.5 terbukti bahwa uji Wilcoxon *signed-rank* dua sisi pada **`n = 5` fold** memiliki **batas bawah eksak `p_min = 2 / 2^5 = 0,0625`**, sehingga **tidak pernah bisa mencapai `α = 0,05`** bahkan saat model menang di 5/5 fold. Oleh karena itu, Tahap 6–8 menerapkan kerangka uji statistik tiga lapis:

| Lapis Uji | Unit Observasi | Ukuran Sampel | Metode | Peran & Batasan |
| --- | --- | ---: | --- | --- |
| **1. Primer (Disarankan)** | **Skor per subjek (OOF)** | **`n = 21` subjek latih** *(independen antar-subjek!)* | Paired **Wilcoxon signed-rank** (atau paired *t-test* hanya bila selisih lulus Shapiro-Wilk) + **paired subject bootstrap 95% CI** (`B = 10.000`, `seed = 42`) + **rank-biserial effect size** | Daya uji jauh lebih kuat (`p_min ≈ 9,5 × 10⁻⁷`), menghormati struktur grup subjek (bebas pseudoreplikasi antar-window overlap 50%!). Koreksi **Holm-Bonferroni** saat membandingkan banyak pasangan model. |
| **2. Sekunder (Diagnostik)** | **Prediksi OOF berpasangan** (correct/incorrect, & khusus subset `SITTING n = 1.286`) | `n = 7.352` window (`1.286` `SITTING`) | **McNemar's exact / continuity-corrected test** (`b` vs `c` discordant pairs) | Sensitif untuk melihat pola perbaikan kasus `SITTING`. **Peringatan eksplisit:** window bersebelahan overlap 50% bersifat autokorelasi temporal sehingga *p-value* McNemar cenderung *anti-conservative* (terlalu kecil); jangan dijadikan satu-satunya dasar klaim signifikansi! |
| **3. Deskriptif** | **Skor per fold** | `n = 5` fold | `mean ± std`, `min..max`, `wins/5`, *delta pp* | Menilai stabilitas kasar dan varian ukuran fold; *p-value* Wilcoxon `n=5` tidak dijadikan syarat tunggal signifikansi. |

---

## 4. Strategi Explainability & Audit Kesalahan

Setelah kandidat terbaik terpilih pada CV (dan untuk model final di Tahap 8 pada test set **hanya** sebagai analisis pasca-evaluasi, bukan tuning):
- **Permutation Importance** (diukur pada data *held-out* val/test, `scoring='f1_macro'`, bukan training data!) dengan pemeriksaan stabilitas antar-seed serta catatan efek substitusi fitur kolinear.
- **Koefisien `LogisticRegression` terstandar** / **error inspection `SITTING ↔ STANDING`** per subjek (mengidentifikasi subjek mana yang paling sering memicu *confusion*, konsisten dengan variasi orientasi smartphone!).
- *(Opsional ringan)* **Partial Dependence / 1D feature inspection** pada fitur teratas (`tGravityAcc-mean()-Y`, `angle(Y,gravityMean)`, `fBodyGyro-meanFreq()-X`) — tanpa mengklaim kausalitas fisik dari korelasi prediktif.

---

## 5. Kriteria Seleksi Akhir & Prinsip Parsimoni

Model melaju ke Tahap 8 (`official test set`) berdasarkan urutan prioritas **CV saja**:
1. **Macro F1 per-subjek / OOF** tertinggi dan teruji terhadap pesaing utama (uji per-subjek + bootstrap CI).
2. **`SITTING` Recall & F1** kuat (minim salah ke `STANDING`/`LAYING`, precision tetap sehat).
3. Tidak menunjukkan celah *train–val overfitting* mencurigakan maupun tanda kebocoran.
4. **Parsimoni:** Jika model kompleks (mis. ensemble/stacking/CNN) tidak mengalahkan model lebih sederhana secara meyakinkan pada uji per-subjek, **pilih model yang lebih sederhana dan cepat**.
