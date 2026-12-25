# METHODOLOGY_PLAN.md — Rencana Metodologi Penelitian & Arsitektur Reminder

**Tahap:** Tahap 2 — Problem Definition and Methodology  
**Tanggal:** 25 Desember 2026  
**Referensi Teknis:** Disusun mengacu pada dokumentasi resmi pustaka `scikit-learn`, analisis statistik tabular, dan praktik pelatihan PyTorch (khusus opsi Track E), serta mematuhi pedoman integritas ilmiah dan anti-leakage proyek.

---

## 1. Alur Metodologi End-to-End

```mermaid
flowchart TD
    S0["Tahap 1: Audit Workspace, Dataset & Literatur (Selesai)"] --> S1["Tahap 2: Definisi Masalah & Metodologi (Saat Ini)"]
    S1 --> S2["Tahap 3: Setup Python .venv, Data Loading & EDA (Train Only untuk Keputusan)"]
    S2 --> S3["Tahap 4: Preprocessing di dalam Pipeline & Disambiguasi Fitur"]
    S3 --> S4["Tahap 5: Riset Algoritma & Seleksi Kandidat (+ Cek Kebutuhan Track E)"]
    S4 --> S5["Tahap 6: Baseline Benchmarking (StratifiedGroupKFold 5-Fold)"]
    S5 --> S6["Tahap 7: Tuning Hyperparameter, Seleksi Fitur, Ensemble, Opsional CNN"]
    S6 --> S7["Pilih 1 Model Final Terbaik berdasarkan CV (Macro F1 & SITTING)"]
    S7 --> S8["Tahap 8: Buka Official Test Set (2.947, 9 Subjek) SEKALI untuk Evaluasi Final"]
    S8 --> S9["Pengujian Unit Terpisah: Reminder Logic (Data Sintetis Berlabel)"]
```

---

## 2. Strategi Validasi & Pencegahan Data Leakage

| Komponen | Aturan Ketat |
| --- | --- |
| **Pemisahan Train / Test** | Menggunakan split resmi UCI HAR v1.0 yang telah terverifikasi *subject-disjoint*: **Train = 7.352 window (21 subjek)**, **Test = 2.947 window (9 subjek)**, overlap subjek = **0**. |
| **Kunci Official Test Set** | `X_test.txt`, `y_test.txt`, dan `subject_test.txt` **tidak boleh** dipakai untuk EDA keputusan fitur, *scaling*, *feature selection*, pemilihan algoritma, *early stopping*, *threshold tuning*, atau *hyperparameter tuning*. Hanya dibuka **satu kali** pada **Tahap 8**. |
| **Skema Cross-Validation** | Di dalam `train`, gunakan **`StratifiedGroupKFold(n_splits=5)`** dengan `groups=subject_id` (memastikan 21 subjek terbagi menjadi ~4–5 subjek per fold tanpa kebocoran subjek, sekaligus menjaga proporsi 6 kelas di tiap fold). *Verifikasi pada Tahap 3:* pastikan setiap fold memuat keenam kelas dengan jumlah memadai; bila perlu evaluasi kestabilan split. |
| **Penggunaan `subject_id`** | **Dilarang keras** masuk ke matriks fitur `X`; hanya diteruskan ke parameter `groups=` pada splitter CV. |
| **Pipeline Wajib** | Seluruh transformasi berbasis statistik data (`StandardScaler`, `RobustScaler`, `VarianceThreshold`, `SelectKBest`, `PCA`, `SelectFromModel`, maupun normalisasi Z-score per kanal untuk Track E) **wajib berada di dalam `sklearn.pipeline.Pipeline` atau di-fit eksklusif pada training fold**. |
| **Disambiguasi Fitur** | 84 nama fitur duplikat `bandsEnergy()` pada `features.txt` diperiksa nilai numeriknya pada Tahap 3; jika nilainya berbeda antar-sumbu, seluruh 561 kolom dipertahankan dengan penamaan unik (bukan di-drop berdasarkan nama). |
| **Keterbatasan Sumber Asli** | Normalisasi global `[-1, 1]` sudah diterapkan pembuat dataset UCI HAR sebelum rilis publik; dicatat secara transparan sebagai batasan dataset yang tidak dapat diubah. |

---

## 3. Metrik Evaluasi & Uji Statistik

Selaras dengan prinsip integritas eksperimen ML, sitasi terverifikasi, dan analisis statistik yang ketat:

1. **Metrik Seleksi Utama (pada CV):** **Macro F1-score** — memberi bobot setara ke keenam kelas sehingga kelemahan pada kelas `SITTING` tidak tertutup dominasi kelas lain.
2. **Metrik Pendamping Wajib:**
   - Overall **Accuracy** (untuk transparansi & referensi historis Anguita et al., 2013).
   - **Weighted F1**, **Macro Precision**, **Macro Recall**.
   - **Per-class Precision, Recall, F1-score** untuk keenam kelas.
   - **Confusion matrix** (jumlah absolut & normalisasi baris/recall), dilaporkan sebagai agregasi *out-of-fold* (OOF) pada CV dan tunggal pada official test set Tahap 8.
   - Stabilitas antar-subjek: **mean ± std** dan min–max lintas 5 fold (serta evaluasi per-subjek pada model final jika informatif).
3. **Evaluasi Khusus Kelas `SITTING` (ID 4):**
   - `SITTING` Recall, Precision, F1-score.
   - Rincian *false negative*: berapa `SITTING` diprediksi sebagai `STANDING`, `LAYING`, atau aktivitas dinamis.
   - Rincian *false positive*: berapa `STANDING`/`LAYING`/dinamis diprediksi sebagai `SITTING`.
   - Analisis dampak langsung terhadap *false trigger* dan keterlambatan *reminder*.
4. **Efisiensi Komputasi:** Waktu training, ukuran file model, dan estimasi waktu inferensi per window/batch (sebagai pertimbangan *trade-off* performa vs kompleksitas sebagaimana ditekankan Prathama et al., 2026).
5. **Pengujian Statistik (bila membandingkan dua/lebih model kandidat di Tahap 6–7):**
   - Periksa asumsi normalitas & homoskedastisitas (Shapiro-Wilk / Levene) sebelum uji parametrik; mengingat `n = 5` fold kecil dan berkorelasi, prioritaskan **uji non-parametrik** (mis. Wilcoxon signed-rank berpasangan atau Friedman) atau interval kepercayaan berbasis *bootstrap* per-subjek/OOF, dan laporkan *effect size* bersama *p-value*.
   - Visualisasi menggunakan palet *colorblind-safe* (`colorblind` / `viridis`), label sumbu jelas beserta satuan, dan ekspor grafik resolusi tinggi / vektor bila relevan.
6. **Pemisahan Pelaporan:** Skor **CV Validation** dan **Official Test** selalu disajikan di kolom/bagian terpisah dan tidak pernah digabung atau dipertukarkan istilahnya.

---

## 4. Reproducibility & Struktur Kode Modular (Direncanakan Mulai Tahap 3)

Struktur folder hanya dibuat saat mulai digunakan (menghindari folder kosong dini):
- `src/` — modul terpisah: `config.py` (path fleksibel + seed tunggal `RANDOM_SEED = 42`), `data_loader.py` (loader UCI HAR & disambiguasi nama fitur), `pipelines.py` (builder `Pipeline` & hierarchical wrapper), `evaluation.py` (metrik multiclass, analisis `SITTING`, penyimpanan artefak), `reminder.py` (state machine terisolasi dari ML).
- `notebooks/` — notebook eksplorasi dan analisis yang *runnable* end-to-end.
- `tests/` — pengujian unit sederhana (`pytest` / `assert`) untuk loader anti-leakage dan `reminder.py`.
- `experiments/` atau `outputs/` — hasil eksperimen berversi (`EXP-XXX`), JSON konfigurasi, metrik, confusion matrix, plot.
- `models/` — artefak model tersimpan (`.joblib` / `.pt` jika Track E dijalankan) beserta metadata.
- `reports/` — laporan per tahap & evaluasi final.
- `requirements.txt` (atau `pip freeze` aktual) — mencatat versi Python & seluruh library dari `.venv` saat eksekusi.

---

## 5. Rancangan Sistem Pengingat Aktivitas Fisik (Reminder System)

Komponen ini **terisolasi sepenuhnya** dari pipeline training/evaluasi ML dan hanya diuji menggunakan aliran data sintetis yang diberi label eksplisit sebagai *data sintetis pengujian*.

### 5.1 Alur Pemrosesan

```mermaid
flowchart LR
    P["Activity Prediction (y_hat_t, optional p_t, timestamp t)"] --> S["Temporal Smoothing (Majority Vote M-of-N atau Confirm K)"]
    S --> M["Sitting Monitoring (State Machine)"]
    M --> D["Duration Calculation (stride efektif = 1.28 s)"]
    D --> T{"D_sit >= T_sit (Simulasi: 2.700 s / 45 mnt)?"}
    T -- "Ya & Bukan Cooldown" --> R["Reminder Trigger + Mulai Cooldown"]
    T -- "Tidak" --> M
    R --> M
```

### 5.2 State Machine Pengingat

```mermaid
stateDiagram-v2
    [*] --> IDLE_ACTIVE
    IDLE_ACTIVE --> SITTING_CONFIRMED : "Smoothed state == SITTING (K window berturut atau M-of-N)"
    SITTING_CONFIRMED --> IDLE_ACTIVE : "Non-SITTING terkonfirmasi >= T_reset (reset D_sit = 0)"
    SITTING_CONFIRMED --> PAUSED_MISSING : "Jeda timestamp > T_max_gap (timer dibekukan)"
    PAUSED_MISSING --> SITTING_CONFIRMED : "Data kembali & jeda <= T_gap_reset"
    PAUSED_MISSING --> IDLE_ACTIVE : "Jeda > T_gap_reset (reset D_sit = 0)"
    SITTING_CONFIRMED --> REMINDER_TRIGGERED : "D_sit >= T_sit & cooldown habis"
    REMINDER_TRIGGERED --> COOLDOWN : "Emit notifikasi pengingat"
    COOLDOWN --> SITTING_CONFIRMED : "Waktu cooldown T_cooldown selesai & masih SITTING"
    COOLDOWN --> IDLE_ACTIVE : "Non-SITTING terkonfirmasi >= T_reset (reset D_sit = 0)"
```

### 5.3 Spesifikasi Mekanisme & Parameter Simulasi

> **Catatan Penting:** Ambang **45 menit (`2.700 detik`)** digunakan **murni sebagai konfigurasi simulasi rekayasa**, **bukan** klaim atau rekomendasi medis/klinis.

| Mekanisme | Aturan Desain | Parameter Simulasi Default (Dapat Dikonfigurasi) |
| --- | --- | --- |
| **Sitting Threshold (`T_sit`)** | Ambang akumulasi durasi duduk efektif untuk memicu pengingat. | `2.700 detik` (**45 menit**, simulasi) |
| **Timer Accumulation (`dt_eff`)** | Karena sliding window UCI HAR berdurasi `2,56 s` dengan **overlap 50%**, pergeseran waktu (*stride*) antar prediksi berurutan adalah **`1,28 s`**, **bukan** `2,56 s` (mencegah hitung-ganda 2×!). Timer bertambah `min(delta_t, window_stride)` hanya saat state terkonfirmasi `SITTING` dan data valid. | `window_stride = 1,28 s` |
| **Activity Transition** | Transisi antar-state tidak ditentukan oleh satu window mentah tunggal, melainkan keluaran *temporal smoothing*. `SITTING → WALKING/UP/DOWN/STANDING/LAYING` memicu pengecekan *grace period* sebelum reset. | `M-of-N` window atau `K` window konsekutif (mis. `3` dari `5` window ≈ 6,4 s) |
| **Reset (`T_reset`)** | Timer `D_sit` hanya di-reset ke `0` apabila aktivitas non-`SITTING` (mis. `WALKING`, `STANDING`, atau `LAYING`) berlangsung terkonfirmasi selama minimal `T_reset`. Mencegah satu prediksi `STANDING` salah selama 1,28 detik menghapus 44 menit durasi duduk. | `T_reset = 60 s` *(simulasi; dievaluasi sensitivitasnya dalam unit test)* |
| **Cooldown (`T_cooldown`)** | Setelah pengingat dipicu, notifikasi ditekan selama `T_cooldown` agar pengguna tidak menerima pengingat berulang setiap 1,28 detik saat masih duduk. Jika masih duduk setelah cooldown berakhir, pengingat dapat dipicu ulang. | `T_cooldown = 600 s` (10 menit, simulasi) |
| **False Sitting Prediction** | Dua lapis mitigasi: (1) *temporal smoothing* (prediksi `SITTING` tunggal atau terisolasi saat pengguna sedang berjalan tidak masuk ke `SITTING_CONFIRMED`); (2) *opsional* filter probabilitas `p(SITTING) >= conf_min` (bila model mendukung `predict_proba`; prediksi rendah-keyakinan diperlakukan sebagai `UNCERTAIN` sehingga tidak memajukan timer secara agresif). *Trade-off:* smoothing terlalu panjang menambah latensi deteksi awal beberapa detik. | `conf_min = 0,50` (opsional), smoothing `3/5` |
| **Missing Prediction / Gap** | Jika selisih timestamp antar prediksi melebihi `T_max_gap` (mis. sensor mati/drop paket), state masuk `PAUSED_MISSING` dan **timer dibekukan** (tidak mengasumsikan pengguna terus duduk selama data hilang). Jika jeda melebihi `T_gap_reset`, timer di-reset ke `0` karena konteks duduk sebelumnya tidak lagi pasti. | `T_max_gap = 5,0 s`, `T_gap_reset = 300 s` (5 menit, simulasi) |

### 5.4 Keterkaitan dengan Metrik ML
- **Rendahnya Recall `SITTING`** (seperti 87,98% pada Anguita et al., 2013 jika salah sebagai `STANDING` beruntun) berisiko membuat timer gagal naik atau ter-reset prematur.
- **Rendahnya Precision `SITTING`** (`STANDING/LAYING → SITTING` beruntun) berisiko memicu pengingat palsu.
- Keduanya akan dianalisis secara kuantitatif pada Tahap 8 (tanpa mengklaim validasi *real-world* — hanya analisis sensitivitas teoretis dan pengujian unit pada urutan sintetis).
