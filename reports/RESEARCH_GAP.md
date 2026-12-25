# RESEARCH_GAP.md — Analisis Celah Penelitian Berbasis Literatur

**Tahap:** Tahap 2 — Problem Definition and Methodology  
**Tanggal:** 25 Desember 2026  
**Sumber Literatur (seluruhnya telah dibaca full text):**
1. Anguita et al. (2013), *ESANN 2013*, hlm. 437–442 (`papers/Anguita_2013.pdf`, tanpa DOI tercetak).
2. Minarno, Kusuma, & Kurniawan (2021), *TELKOMNIKA* 19(6), hlm. 1857–1864, DOI `10.12928/TELKOMNIKA.v19i6.20994` (`papers/Minarno_2021.pdf`).
3. Prathama, Milliaan, & Ghandy (2026), *Jurnal RESTI* 10(2), hlm. 289–297, DOI `10.29207/resti.v10i2.6936` (diakses full text open-access).

> **Prinsip Kejujuran Ilmiah:** Dokumen ini membedakan secara tegas antara **Fakta Paper**, **Temuan Audit**, dan **Celah yang Ditangani Proyek Ini**. Proyek ini **tidak** mengklaim kebaruan (*novelty*) algoritmik yang tidak dapat dibuktikan, dan **tidak** membandingkan angka UCI HAR v1.0 secara setara dengan HARTH v2.0.

---

## 1. Pemetaan Celah Penelitian pada Lima Fokus Utama

### 1.1 Kesulitan Membedakan `SITTING` dan `STANDING`
- **Fakta Paper:**
  - *Anguita et al. (2013, hlm. 441, Table 4):* Pada official test set UCI HAR (2.947 window), `SITTING` mencatat recall terendah (**87,98%**, tercetak 88%; 432/491) dengan **57 window salah diklasifikasikan sebagai `STANDING`**, yang sekaligus menekan precision `STANDING` ke **90,09%** (tercetak 90%). Penulis mengaitkan overlap ini dengan lokasi fisik smartphone di pinggang.
  - *Minarno et al. (2021, hlm. 1859, 1862):* Menyatakan kemiripan pola statis `SITTING` dan `STANDING` sebagai sumber error utama. Pada `Table 5` (hlm. 1862), masih terjadi 29 + 22 = **51 kesalahan** bolak-balik antara `SITTING` dan `STANDING` *(jumlah baris/kolom mengindikasikan transposisi; lihat `LITERATURE_REVIEW.md`)*.
  - *Prathama et al. (2026, hlm. 292, 294–295):* Pada HARTH v2.0 yang memakai dua accelerometer (**punggung bawah & paha kanan**), `sitting (#7)` justru sangat terpisah (Model A: `5.129/5.135` benar, 0 salah ke `standing`), sementara kebingungan berpindah ke `walking`, `shuffling`, dan `standing`.
- **Interpretasi:** Orientasi sensor di pinggang (UCI HAR) tidak memiliki informasi sudut paha yang secara fisik memisahkan duduk dari berdiri.
- **Celah untuk Proyek Ini:** Diperlukan analisis fitur, ablasi sensor (accelerometer vs gyroscope vs gravity/angle), serta perbandingan strategi pemodelan yang dievaluasi secara khusus pada precision/recall/F1 **`SITTING`** dan error `SITTING ↔ STANDING`.

### 1.2 Static versus Dynamic Activity Classification
- **Fakta Paper:**
  - *Anguita et al. (2013, hlm. 440–441):* Menggunakan klasifikasi 6 kelas datar (*flat MC-SVM OVA*) tanpa pemisahan tahap *static* vs *dynamic*.
  - *Minarno et al. (2021, hlm. 1858, 1861–1862):* Mengusulkan pendekatan *Divide and Conquer* (memisahkan SA dan DA) pada 1D-CNN sinyal mentah `(128, 9)` dan melaporkan akurasi 97%.
- **Temuan Audit:** Pada Minarno et al. (2021), tidak terdapat pembandingan terkontrol terhadap model 6-kelas langsung dengan protokol validasi identik, dan terdapat ambiguitas `"validation data"` (2.947 sampel) serta ketidaksesuaian `Table 2` / transposisi `Table 5`.
- **Celah untuk Proyek Ini:** Belum ada perbandingan **bebas leakage dan *subject-disjoint*** antara klasifikasi 6 kelas langsung (*Track A*) dan klasifikasi hierarkis *Static/Dynamic* (*Track B*) menggunakan fitur dan pembagian fold CV yang **identik** pada UCI HAR v1.0, disertai analisis propagasi error dari tahap 1 ke tahap 2.

### 1.3 Kebutuhan Temporal Context
- **Fakta Paper:**
  - *Anguita et al. (2013, hlm. 439):* Memakai jendela statis 2,56 detik (overlap 50%); setiap window diprediksi secara independen tanpa konteks urutan antar-window.
  - *Prathama et al. (2026, hlm. 290–295):* Memodelkan konteks temporal melalui `ResBLSTM`/`ResLSTM` + *Attention* dan melaporkan bahwa *soft labeling* meningkatkan Accuracy ketiga model (+0,29 s.d. +0,38 pp) serta Macro F1 Model A (+2,28 pp) dan C (+2,56 pp) dengan merepresentasikan ketidakpastian transisi. Namun, *soft labeling* justru menurunkan Macro F1 Model B (−3,70 pp), rumus konstruksi soft label tidak dirinci, dan pembagian `80:10:10 stratified` dilakukan setelah sliding window overlap 50% (berisiko kebocoran subjek & sinyal tumpang tindih).
- **Celah untuk Proyek Ini:** Dalam lingkup dataset tabular UCI HAR v1.0 tanpa label transisi, pemodelan *temporal context* secara langsung pada tingkat klasifikasi window terbatas. Namun, prinsip konteks temporal dapat diadopsi secara realistis pada dua lapisan: (a) **Track E opsional** (1D-CNN pada sinyal mentah 128 langkah waktu dengan validasi *subject-disjoint*), dan (b) **temporal smoothing** di lapisan monitoring durasi agar prediksi sesaat yang tidak stabil tidak langsung mengubah status duduk.

### 1.4 Class-Wise Performance & Rigor Evaluasi
- **Fakta Paper & Temuan Audit:**
  - *Anguita et al. (2013, hlm. 440–441):* Melaporkan confusion matrix per-kelas, precision, recall, dan accuracy pada official test set, tetapi tidak melaporkan **Macro F1** secara eksplisit serta tidak menjelaskan apakah 10-fold CV bersifat *subject-grouped*.
  - *Minarno et al. (2021, hlm. 1861–1863):* Mencampur istilah *validation* dan kemungkinan *official test set* saat tuning 100 kombinasi model, serta menyamakan *precision* dengan *accuracy* di kesimpulan.
  - *Prathama et al. (2026, hlm. 292–295):* Menunjukkan dengan baik mengapa **Macro F1** penting pada dataset timpang (Model B: Acc 90,63% tetapi Macro F1 hanya 63,11%), namun menerapkan split *stratified* acak pada window ber-overlap 50% sehingga rentan *leakage*.
- **Celah untuk Proyek Ini:** Menggabungkan kelebihan pelaporan **Macro F1 / per-class metrics / kompleksitas model** (pelajaran dari Prathama et al., 2026) dengan **disiplin *subject-disjoint* CV + penguncian *official test set*** (menghindari kelemahan Minarno et al. dan Prathama et al.).

### 1.5 Pengingat Aktivitas Berdasarkan Durasi
- **Fakta Paper:** Ketiga paper berhenti pada pengenalan aktivitas (klasifikasi per window) dan **tidak merancang maupun menguji** logika pemantauan durasi duduk atau mekanisme pemicu pengingat aktivitas fisik.
- **Celah untuk Proyek Ini:** Menjembatani keluaran klasifikasi window menjadi komponen **monitoring durasi duduk & pengingat aktivitas** yang terpisah secara arsitektural, bebas hitung-ganda window ber-overlap (menggunakan *stride* efektif 1,28 detik), dan tahan terhadap *noise* prediksi serta data hilang (diuji pada skenario sintetis berlabel eksplisit).

---

## 2. Diagram Pemetaan Literatur → Celah → Desain Proyek

```mermaid
flowchart TD
    P1["Anguita et al. (2013): UCI HAR 561 fitur, MC-SVM test 96.37%, SITTING recall 87.98%"]
    P2["Minarno et al. (2021): Divide & Conquer 1D-CNN (128x9), audit isu val/test & Table 5"]
    P3["Prathama et al. (2026): HARTH v2.0 (dataset berbeda), Macro F1 & kompleksitas, audit isu split overlap"]

    G1["Celah 1: Overlap SITTING vs STANDING di posisi pinggang"]
    G2["Celah 2: Belum ada uji fair flat vs hierarkis (subject-disjoint)"]
    G3["Celah 3: Risiko leakage & kurangnya metrik Macro F1 / per-class"]
    G4["Celah 4: Ketiadaan konteks temporal di hilir prediksi"]
    G5["Celah 5: Ketiadaan komponen reminder durasi yang modular & teruji"]

    D1["Track A vs B: Direct 6-class vs Hierarchical (fold identik)"]
    D2["Track C: Seleksi fitur, PCA, dan ablasi sensor"]
    D3["Track D/E: Ensemble & opsional 1D-CNN raw signal"]
    D4["Evaluasi ketat: StratifiedGroupKFold + locked official test + Macro F1 & SITTING"]
    D5["Komponen Reminder Terpisah: Smoothing, Reset, Cooldown, Gap Handling"]

    P1 --> G1
    P1 --> G3
    P2 --> G1
    P2 --> G2
    P2 --> G3
    P3 --> G3
    P3 --> G4
    P1 --> G5
    P2 --> G5
    P3 --> G5

    G1 --> D2
    G1 --> D4
    G2 --> D1
    G3 --> D4
    G4 --> D3
    G4 --> D5
    G5 --> D5
```

---

## 3. Batas Klaim Novelty (Anti-Overclaiming)

Proyek ini **secara eksplisit TIDAK mengklaim**:
- Penemuan algoritma *machine learning* atau arsitektur *deep learning* baru.
- Mengungguli angka publikasi *Minarno et al. (2021)* (97%) atau *Prathama et al. (2026)* (96,21% pada HARTH v2.0) sebagai perbandingan langsung — karena protokol validasi dan/atau dataset berbeda.
- Validasi klinis atau medis dari ambang duduk 45 menit.
- Validasi *real-world* sistem pengingat hanya dari pengujian offline UCI HAR v1.0.

Kontribusi berada pada **ketepatan metodologi evaluasi *subject-disjoint***, **perbandingan empiris terkontrol lintas strategi pemodelan**, **analisis mendalam keandalan kelas `SITTING`**, dan **rekayasa komponen logika pengingat yang teruji secara unit**.
