# PROBLEM_DEFINITION.md — Definisi Masalah Penelitian

**Judul Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 2 — Problem Definition and Methodology  
**Tanggal:** 25 Desember 2026  
**Status Eksekusi:** Rancangan metodologi (belum ada preprocessing, kode, maupun training yang dijalankan).

---

## 1. Masalah Utama

> **Bagaimana membangun model Machine Learning yang dapat mengenali enam aktivitas fisik berdasarkan fitur accelerometer dan gyroscope smartphone, serta memanfaatkan hasil klasifikasi untuk memonitor aktivitas duduk dan memberikan pengingat aktivitas fisik?**

---

## 2. Problem Statement

Aktivitas duduk berkepanjangan merupakan salah satu konteks perilaku yang ingin dimonitor secara otomatis menggunakan sensor bawaan smartphone (accelerometer dan gyroscope). Namun, pada klasifikasi aktivitas manusia (*Human Activity Recognition*, HAR) berbasis smartphone di posisi pinggang seperti dataset **UCI HAR v1.0** (Anguita et al., 2013), akurasi keseluruhan yang tinggi dapat menyembunyikan kelemahan kritis pada kelas statis tertentu — khususnya **`SITTING`**. Pada baseline MC-SVM Anguita et al. (2013, hlm. 441), `SITTING` memiliki recall terendah (**87,98%**) karena 57 dari 491 window tertukar dengan `STANDING`.

Kesalahan klasifikasi `SITTING` berdampak langsung pada komponen pengingat aktivitas fisik: *false negative* (`SITTING → STANDING`) dapat menunda atau menggagalkan pemicuan pengingat, sedangkan *false positive* (`STANDING/LAYING → SITTING`) dapat memicu pengingat keliru. Selain itu, sebagian literatur HAR yang dianalisis mengandung risiko metodologis — seperti ambiguitas pemisahan *validation* vs *official test set* pada Minarno et al. (2021) dan pemisahan *stratified* acak pada window ber-overlap 50% pada Prathama et al. (2026) — sehingga diperlukan protokol evaluasi **subject-disjoint**, bebas *data leakage*, dan berfokus pada keandalan per-kelas.

---

## 3. Research Objectives

1. **RO1 — Membangun pipeline klasifikasi multikelas bebas leakage** untuk enam aktivitas UCI HAR v1.0 (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) dengan validasi *group-aware* berbasis `subject_id` dan penguncian *official test set* hingga evaluasi akhir.
2. **RO2 — Mengevaluasi secara objektif dan komprehensif berbagai strategi pemodelan**, mencakup klasifikasi 6 kelas langsung (*direct*), klasifikasi hierarkis (*static vs dynamic*), seleksi fitur / reduksi dimensi (termasuk ablasi sensor), ensemble learning, serta eksperimen opsional CNN 1D pada sinyal inersia mentah.
3. **RO3 — Menganalisis kinerja kelas `SITTING` secara mendalam**, termasuk recall, precision, F1-score, pola misklasifikasi terhadap `STANDING` dan `LAYING`, serta perbandingan terhadap metrik agregat (**Macro F1**, Weighted F1, Accuracy).
4. **RO4 — Merancang dan menguji secara terisolasi komponen logika pengingat aktivitas fisik** (*activity duration monitoring*) berbasis aliran prediksi aktivitas — lengkap dengan *temporal smoothing*, akumulasi durasi bebas hitung-ganda, mekanisme *reset*, *cooldown*, serta penanganan *false prediction* dan *missing prediction*.

---

## 4. Research Questions

| ID | Pertanyaan Penelitian | Tujuan Terkait |
| --- | --- | --- |
| **RQ1** | Bagaimana performa model *direct six-class classification* pada dataset UCI HAR v1.0 ketika dievaluasi secara ketat menggunakan validasi *subject-disjoint* (`StratifiedGroupKFold`) tanpa *data leakage*? | RO1, RO2 |
| **RQ2** | Apakah pendekatan klasifikasi hierarkis (*Static vs Dynamic* lalu sub-klasifikasi) meningkatkan kinerja — khususnya **Macro F1** dan recall/F1 kelas `SITTING` — dibandingkan klasifikasi 6 kelas langsung pada protokol validasi yang sama? | RO2, RO3 |
| **RQ3** | Bagaimana pengaruh seleksi fitur, reduksi dimensi, dan subset sinyal (mis. accelerometer vs gyroscope vs kombinasi) terhadap performa generalisasi, diskriminasi `SITTING` vs `STANDING`, serta efisiensi model? | RO2, RO3 |
| **RQ4** | Apakah *ensemble learning* (dan secara opsional 1D-CNN pada sinyal mentah `128 × 9`) memberikan peningkatan signifikan secara konsisten dibanding model tunggal terbaik pada *cross-validation* antar-subjek? | RO2, RO3 |
| **RQ5** | Bagaimana merancang logika pemantauan durasi duduk dan pemicu pengingat yang terpisah dari model ML agar tahan terhadap prediksi `SITTING` palsu singkat, jeda sesaat, dan kehilangan data (*missing prediction*) pada pengujian unit sintetis? | RO4 |

---

## 5. Tipe Masalah Machine Learning

| Komponen | Spesifikasi |
| --- | --- |
| **Paradigma** | *Supervised Learning* |
| **Tugas** | *Multiclass Classification* (6 kelas saling eksklusif) |
| **Label Target** | `y` ∈ `{1: WALKING, 2: WALKING_UPSTAIRS, 3: WALKING_DOWNSTAIRS, 4: SITTING, 5: STANDING, 6: LAYING}` |
| **Input Utama** | 561 fitur hasil ekstraksi sensor accelerometer & gyroscope per window 2,56 detik (`X_train.txt`, `X_test.txt`; setelah disambiguasi 84 nama duplikat di Tahap 3) |
| **Input Opsional (Track E)** | 9 kanal sinyal inersia mentah `128` langkah waktu (`Inertial Signals`, 50 Hz) |
| **Variabel Grup (BUKAN Fitur)** | `subject_id` (1–30) — **dilarang keras** dipakai sebagai fitur prediktif; hanya digunakan untuk pemisahan grup pada CV |
| **Unit Observasi** | Satu sliding window berdurasi 2,56 detik dengan overlap 50% (pergeseran efektif / *stride* = **1,28 detik**) |

### Perbedaan Klasifikasi Aktivitas vs Monitoring Durasi Aktivitas

| Aspek | Klasifikasi Aktivitas (Model ML) | Monitoring Durasi Aktivitas (Reminder Logic) |
| --- | --- | --- |
| **Sifat** | *Stateless* — memetakan fitur satu window menjadi label/probabilitas: $f(x_t) \to (\hat{y}_t, p_t)$ | *Stateful* — mengakumulasi riwayat prediksi berurutan dari waktu ke waktu |
| **Unit Waktu** | Satu window tunggal (2,56 detik) | Akumulasi rentang waktu efektif (*stride* = 1,28 detik per window ber-overlap 50%) |
| **Input / Output** | Input: vektor sensor → Output: kelas aktivitas (1–6) | Input: urutan `(timestamp, ŷ_t, p_t)` → Output: status duduk, durasi `D_sit`, sinyal *trigger* |
| **Evaluasi** | Accuracy, Macro/Weighted F1, per-class Precision/Recall/F1, Confusion Matrix (pada data UCI HAR nyata) | Pengujian unit logika *state machine* (pada skenario **data sintetis pengujian**, bukan klaim validasi lapangan) |
| **Ketergantungan** | Tidak tahu apakah pengguna sudah duduk 10 detik atau 45 menit | Bergantung pada kualitas $\hat{y}_t$ (terutama recall/precision `SITTING`), namun diisolasi dari proses training ML |

```mermaid
flowchart LR
    subgraph MLS["Komponen ML (Stateless, UCI HAR v1.0)"]
        A["Sensor Window (561 fitur atau 9x128 raw)"] --> B["Pipeline Preprocessing + Classifier"]
        B --> C["Prediksi Window (y_hat_t, p_t)"]
    end
    subgraph REM["Komponen Reminder (Stateful, Terpisah dan Unit-Testable)"]
        C --> D["Temporal Smoothing"]
        D --> E["Sitting State Machine & Duration Tracker"]
        E --> F["Reminder Trigger (Simulasi T_sit = 45 mnt)"]
    end
    subgraph OUT["Di Luar Scope Proyek"]
        G["App Android / Sensor Real-time / Deployment / Dashboard"]
    end
    F -. "Tidak diimplementasikan" .-> G
```

---

## 6. Research Gap (Ringkasan)

Uraian rinci berbasis ketiga paper disajikan pada `RESEARCH_GAP.md`. Secara singkat, proyek ini merespons lima celah teramati: (1) recall `SITTING` yang masih rendah/overlap dengan `STANDING` pada sensor pinggang, (2) perlunya pengujian *fair* antara *direct* vs *hierarchical static/dynamic classification*, (3) kurangnya integrasi konteks temporal dan ketidakpastian batas window dalam kerangka evaluasi bebas leakage, (4) kebutuhan metrik *class-wise* & **Macro F1** dengan pemisahan ketat `validation` vs `official test`, serta (5) tidak adanya rancangan komponen pengingat berbasis durasi yang teruji secara modular pada ketiga paper rujukan.

---

## 7. Expected Contributions

Kontribusi yang realistis dan dapat dibuktikan dalam ruang lingkup proyek:
1. **Pipeline penelitian HAR yang reproducible dan bebas data leakage** pada UCI HAR v1.0 (disambiguasi 84 nama duplikat, `StratifiedGroupKFold` berbasis `subject_id`, `Pipeline` per fold, *official test set* terkunci hingga Tahap 8).
2. **Perbandingan empiris terkontrol** antara *direct 6-class*, *hierarchical (static/dynamic)*, variasi fitur/reduksi dimensi (termasuk ablasi sensor), ensemble learning, serta (opsional) 1D-CNN sinyal mentah dengan skema fold identik.
3. **Evaluasi mendalam khusus kelas `SITTING`** (analisis trade-off precision/recall/F1 dan pola misklasifikasi `SITTING ↔ STANDING/LAYING`) untuk mendukung keandalan aplikasi pengingat.
4. **Komponen logika pengingat aktivitas fisik yang modular dan terverifikasi secara unit** (dengan skenario sintetis berlabel eksplisit untuk *smoothing*, *reset*, *cooldown*, *false sitting*, dan *missing prediction*).

*(Proyek ini **tidak** mengklaim penemuan algoritma baru, rekor state-of-the-art lintas dataset, maupun validasi medis/real-world.)*

---

## 8. Scope & Limitations

### Scope
- Berhenti pada **final model evaluation** (Tahap 8) pada official test set UCI HAR v1.0 beserta dokumentasi dan artefak eksperimen.
- Komponen reminder logic hanya berupa modul Python terpisah yang diuji dengan unit test sintetis.
- **Tidak mencakup:** aplikasi Android, integrasi sensor real-time, cloud deployment, web dashboard, atau model serving.

### Limitations
1. **Kondisi dataset laboratorium:** UCI HAR v1.0 direkam pada 30 sukarelawan (usia 19–48 tahun) dengan protokol terstruktur di lingkungan terkontrol; tidak mencerminkan penuh perilaku *free-living* (berbeda dari HARTH v2.0 pada Prathama et al., 2026).
2. **Penempatan sensor tunggal di pinggang:** Posisi pinggang (Samsung Galaxy S II) membatasi pemisahan sudut paha antara `SITTING` dan `STANDING`, tidak seperti penempatan paha pada HARTH v2.0.
3. **Pra-normalisasi dataset asli:** Fitur 561 telah dinormalisasi global ke `[-1, 1]` oleh pembuat dataset; kita tidak dapat mengulang normalisasi pra-split tersebut dan mendokumentasikannya sebagai batasan sumber.
4. **Tidak ada kelas transisi maupun durasi duduk alami:** Protokol UCI HAR hanya memuat durasi aktivitas statis singkat (15 detik per ulangan) tanpa transisi berlabel.
5. **Ambang simulasi 45 menit bukan klaim medis:** Nilai `T_sit = 45 menit` ditetapkan murni sebagai parameter konfigurasi simulasi rekayasa, bukan rekomendasi kesehatan atau bukti klinis.
6. **Tidak ada validasi real-world reminder:** Kinerja logika pengingat hanya diuji pada urutan sintetis/simulasi, bukan studi pengguna nyata.
7. **Keterbatasan perangkat lokal:** Drive `B:` hanya menyisakan **13,8 GB** bebas; pemasangan library berat (mis. PyTorch CUDA untuk Track E) perlu dievaluasi cermat sebelum Tahap 5.
