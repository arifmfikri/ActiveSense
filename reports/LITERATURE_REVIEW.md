# LITERATURE_REVIEW.md — Tinjauan Literatur & Audit Metodologi Kritis

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 1 — Workspace, Dataset, and Literature Audit  
**Tanggal Audit:** 25 Desember 2026  
**Standar Sitasi:** Seluruh klaim di bawah berasal dari pembacaan **full text** (bukan sekadar abstrak). Setiap bagian memisahkan secara tegas **Fakta Paper**, **Interpretasi / Temuan Audit**, dan **Belum Terverifikasi / Hipotesis**.

---

## 1. Anguita et al. (2013) — Paper Original Dataset UCI HAR

### Metadata Bibliografi
- **Penulis:** Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, Jorge L. Reyes-Ortiz
- **Judul:** *A Public Domain Dataset for Human Activity Recognition Using Smartphones*
- **Publikasi:** *ESANN 2013 proceedings, European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning*, Bruges (Belgium), 24–26 April 2013, **hlm. 437–442** (PDF hal. 1–6), i6doc.com publ., ISBN `978-2-87419-081-0`.
- **URL di PDF:** `http://www.i6doc.com/en/livre/?GCOI=28001100131010`
- **DOI:** **Tidak tercantum di dalam PDF** (status: *belum terverifikasi*, tidak dikarang).
- **Sumber:** File lokal workspace `papers/Anguita_2013.pdf`.

### Analisis Lengkap (dengan Nomor Halaman Jurnal / PDF)

| Aspek | Temuan dari Full Text (Fakta Paper) | Halaman (Jurnal / PDF) |
| --- | --- | --- |
| **Data acquisition** | Protokol aktivitas laboratorium terkontrol; tiap sukarelawan menjalankan protokol 2 kali (percobaan 1: smartphone tetap di sisi kiri sabuk; percobaan 2: posisi penempatan bebas sesuai preferensi pengguna) dengan jeda istirahat 5 detik antar aktivitas (`Table 1`, total 192 detik). Ground truth dicatat lewat antarmuka visual. | hlm. 438 / PDF hal. 2 |
| **Smartphone device** | Samsung Galaxy S II, dipasang di pinggang (*waist-mounted*). | hlm. 438 / PDF hal. 2 |
| **Sensor** | Accelerometer triaksial (akselerasi linear) dan gyroscope triaksial (kecepatan sudut) bawaan smartphone. | hlm. 438 / PDF hal. 2 |
| **Sampling frequency** | 50 Hz. | hlm. 438 / PDF hal. 2 |
| **Subjek** | 30 sukarelawan, rentang usia 19–48 tahun. | hlm. 438 / PDF hal. 2 |
| **Aktivitas (6 kelas)** | *Standing, sitting, laying down, walking, walking downstairs, walking upstairs* (`Table 1` mencantumkan durasi: static 15 detik/ulangan, walk 15 detik, stairs 12 detik). | hlm. 438 / PDF hal. 2 |
| **Windowing** | Fixed-width sliding window berdurasi **2,56 detik** (`2,56 × 50 = 128` sampel, pangkat dua untuk efisiensi FFT), didasarkan pada kadens berjalan rata-rata [90, 130] langkah/menit (min 1,5 langkah/detik) dan asumsi kecepatan minimum 50% untuk lansia/disabilitas. | hlm. 439 / PDF hal. 3 |
| **Overlap** | **50%** antar window berurutan. | hlm. 439 / PDF hal. 3 |
| **Signal preprocessing** | Median filter + filter low-pass Butterworth orde 3 dengan cutoff **20 Hz** (karena 99% energi gerak tubuh di bawah 15 Hz). Pemisahan akselerasi tubuh vs gravitasi menggunakan filter Butterworth low-pass cutoff **0,3 Hz**. Sinyal tambahan: turunan waktu (*jerk* `da/dt` dan *angular acceleration* `dw/dt`), magnitudo Euclidean, dan FFT → total **17 sinyal** (`Table 2`). | hlm. 438–439 / PDF hal. 2–3 |
| **Feature extraction** | **561 fitur** domain waktu dan frekuensi per window dari 17 ukuran (`Table 3`): `mean`, `std`, `mad`, `max`, `min`, `sma`, `energy`, `iqr`, `entropy`, `arCoeff`, `correlation`, `maxFreqInd`, `meanFreq`, `skewness`, `kurtosis`, `energyBand`, `angle`. | hlm. 439–440 / PDF hal. 3–4 |
| **Partisi dataset** | Tertulis *"70% of the data were selected for training and the remaining 30% for testing"*. *(Audit vs `README.txt` & data aktual: sebenarnya 70% **sukarelawan** = 21 train / 9 test, 7.352 / 2.947 window.)* | hlm. 439–440 / PDF hal. 3–4 |
| **Algoritma (SVM)** | Multiclass SVM (MC-SVM), skema One-Vs-All (OVA), kernel Gaussian; hyperparameter dipilih melalui **10-fold Cross Validation**. | hlm. 440 / PDF hal. 4 |
| **Hasil evaluasi** | **Official test set** (2.947 pola): akurasi keseluruhan tercetak **96%** (hitung ulang eksak dari `Table 4`: `2.840 / 2.947 = 96,37%`). Diklaim unggul 7% dibanding dataset sebelumnya yang hanya memakai accelerometer. | hlm. 440–441 / PDF hal. 4–5 |
| **Confusion matrix (`Table 4`)** | Baris = aktual, Kolom = prediksi. `WK`: 492/496 (Rec 99,19%, Prec 95,72%); `WU`: 451/471 (Rec 95,75%, Prec 98,04%); `WD`: 410/420 (Rec 97,62%, Prec 98,80%); **`ST (Sitting)`: 432/491 (Rec 87,98% [tercetak 88%], Prec 96,86% [tercetak 97%])**, dengan **57 salah ke `Standing` dan 2 ke `W. Upstairs`**; `SD (Standing)`: 518/532 (Rec 97,37%, Prec 90,09% [tercetak 90%]), dengan 14 salah ke `Sitting`; `LD`: 537/537 (100% / 100%). | hlm. 441 / PDF hal. 5 |
| **Limitations** | Overlap misklasifikasi signifikan pada aktivitas non-dinamis, khususnya **`SITTING` (recall terendah 88%)** vs `STANDING`, yang dikaitkan dengan posisi fisik smartphone di pinggang. Kompleksitas komputasi, daya baterai, dan pemrosesan real-time belum dievaluasi. | hlm. 441 / PDF hal. 5 |

**Catatan Audit / Hal Belum Terverifikasi:**
- *Fakta:* `Table 1` (hlm. 438) mengulang label `Walk Downstairs (1)` dan `Walk Upstairs (2)` dua kali (salah penomoran minor).
- *Belum terverifikasi:* Paper tidak menjelaskan apakah 10-fold CV pemilihan hyperparameter SVM bersifat subject-grouped (`GroupKFold`) atau acak antar-window.

---

## 2. Minarno, Kusuma, & Kurniawan (2021) — Divide and Conquer CNN

### Metadata Bibliografi
- **Penulis:** Agus Eko Minarno, Wahyu Andhyka Kusuma, Yoga Anggi Kurniawan (Universitas Muhammadiyah Malang)
- **Judul:** *Human activity recognition for static and dynamic activity using convolutional neural network*
- **Jurnal:** *TELKOMNIKA Telecommunication, Computing, Electronics and Control*, Vol. 19, No. 6, December 2021, **hlm. 1857–1864** (PDF hal. 1–8), ISSN `1693-6930`.
- **DOI:** `10.12928/TELKOMNIKA.v19i6.20994` (tercetak di hlm. 1857).
- **Riwayat:** Received Jul 15, 2020; Revised Jun 28, 2021; Accepted Jul 9, 2021.
- **Sumber:** File lokal workspace `papers/Minarno_2021.pdf`. *(Nama resmi penerbit tidak dicetak eksplisit di PDF; domain jurnal: `http://journal.uad.ac.id/index.php/TELKOMNIKA` — ditandai belum terverifikasi dari PDF.)*

### Analisis Lengkap (dengan Nomor Halaman Jurnal / PDF)

| Aspek | Temuan dari Full Text (Fakta Paper) | Halaman (Jurnal / PDF) |
| --- | --- | --- |
| **Pendekatan Divide & Conquer** | Memecah klasifikasi 6 aktivitas menjadi dua sub-masalah: *Static Activities* (SA: standing, sitting, laying) dan *Dynamic Activities* (DA: walking, walking upstairs, walking downstairs), lalu menggabungkannya kembali untuk klasifikasi 6 kelas (diawali pemisahan biner 2 kelas SA vs DA). | hlm. 1858, 1861–1862 / PDF hal. 2, 5–6 |
| **Raw signals vs engineered features** | **Terverifikasi menggunakan raw inertial signals**, **bukan** 561 engineered features: `Table 3`, `Table 4`, dan `Figure 6` secara konsisten menetapkan `input_shape (128, 9)` (128 time steps × 9 kanal sinyal inersia UCI HAR). *Catatan:* `Figure 2` (hal. 1860) memplot fitur `tBodyAccMag-mean()` hanya untuk ilustrasi visual, dan `Figure 3` (t-SNE) tidak merinci apakah inputnya sinyal mentah atau 561 fitur. | hlm. 1859–1861, 1863 / PDF hal. 3–5, 7 |
| **CNN architecture (2-class, `Table 3` & `Figure 6`)** | `Input(128, 9)` → `Conv1D(32, k=3, ReLU, he_uniform)` → `Conv1D(32, k=3, ReLU, he_uniform)` → `Dropout(0.6)` → `MaxPooling1D(2)` → `Flatten` → `Dense(50, ReLU)` → `Dense(2, Softmax)`; `Adam(lr=0.001)`, `nb_epoch=100`. | hlm. 1861, 1863 / PDF hal. 5, 7 |
| **Hyperparameter tuning (`Table 4`)** | Random search sebanyak **100 model** untuk masing-masing SA/DA: Filter L1 `{28, 32, 42}` *(narasi menulis 28, 43, 42)*, Filter L2 `{16, 24, 42}`, Kernel `{3, 5, 7}`, Dropout `0.45–0.7`, Pool `{2, 3, 5}`, Dense `{16, 32, 64}`, Output `Dense(3, Softmax)`, Optimizer `{Adam, rmsprop}`, LR `0.00065–0.004`, Batch `{16, 32, 64}`, Epoch `{35, 40}`, L2 regularizer tertulis `0,3` / `(0, 2)`. | hlm. 1861 / PDF hal. 5 |
| **Validation methodology** | Melaporkan skor pada `"validation data"`: SA **97% train / 96% val** (`Figure 4`); DA **100% train / 97,4% val** (`Figure 5`); model gabungan **98,3% train / 97% val**. Tidak dijelaskan apakah ada split validasi terpisah dari official test set maupun apakah subject-disjoint. | hlm. 1861–1862 / PDF hal. 5–6 |
| **Accuracy** | Tercetak **97%** (hitung ulang eksak diagonal `Table 5`: `2.859 / 2.947 = 97,01%`). | hlm. 1862 / PDF hal. 6 |
| **Sitting & Standing performance (`Table 5`)** | Sel confusion matrix: `Sitting` baris = `[0,0,0,460,29,0]` (489; tercetak Recall 94,1%), `Standing` baris = `[0,0,0,22,501,0]` (523; tercetak Recall 95,8%), `Laying` baris = `[0,0,0,4,2,537]` (543; tercetak Recall 98,9%). Precision tercetak baris bawah (`Prediction`): `Sitting` 94%, `Standing` 94%, `Laying` 100%. | hlm. 1862 / PDF hal. 6 |
| **Limitations & Temuan Audit Kritis** | Lihat rincian audit di bawah. | hlm. 1859–1864 / PDF hal. 3–8 |

### Temuan Audit Metodologi Kritis pada Minarno et al. (2021)
1. **Ketidaksesuaian `Table 2` vs UCI HAR v1.0 aktual** *(fakta)*: `Table 2` (hlm. 1859) mencantumkan **7.415 train / 2.996 test** (+63 / +49 dibanding `7.352 / 2.947` aktual; selisih terjadi pada `W.Down +1`, `Sitting +7/+17`, `Standing +49/+24`, `Laying +6/+8`). Penyebab *belum terverifikasi*.
2. **Transposisi baris/kolom pada `Table 5`** *(fakta numerik)*: Jumlah **baris** `Table 5` (`[497, 449, 446, 489, 523, 543]`) **tidak cocok** dengan `y_test.txt`, sedangkan jumlah **kolom** (`[496, 471, 420, 491, 532, 537]`) **cocok 100%** dengan `y_test.txt`! *Interpretasi:* label `Actual Class` dan `Predicted class` kemungkinan besar tertukar; jika kolom adalah kelas aktual, maka **recall `SITTING` = 460/491 = 93,69%**, **recall `STANDING` = 501/532 = 94,17%**, dan **recall `WALKING_DOWNSTAIRS` = 420/420 = 100%**.
3. **Risiko kebocoran test set** *(fakta + interpretasi)*: Istilah `"validation data"` dipakai untuk memilih dari 100 model sekaligus melaporkan skor akhir pada `2.947` sampel (ukuran official test set UCI HAR). Tidak boleh ditiru; angka 97% tidak dapat diperlakukan setara dengan *unseen held-out test set*.
4. **Inkonsistensi internal & salah kutip** *(fakta)*:
   - `Figure 2` (hlm. 1860) menampilkan 6 kelas **transisi** (`Stand to sit`, dst.) yang tidak ada pada UCI HAR v1.0.
   - `Figure 6` (hlm. 1863) berjudul *"SA and DA combined models"* tetapi hanya menggambar `CNN 2Class` tunggal (`Dense(2)`).
   - `Persamaan (3)` (hlm. 1861) salah cetak penyebut (`TPi+TPi+FNi+TNi`).
   - `Table 4` (hlm. 1861) memuat salah ketik `Cgoice`, `Fided`, dan selisih filter `32` vs `43`.
   - `Conclusion` (hlm. 1863) menyebut nilai Precision (`100%`, `94%`) sebagai `"accuracy"`.
   - `Ref. [22]` untuk dataset UCI HAR justru mengutip paper klasifikasi nodul paru (*Zhang et al., 2019*).
   - `Table 1` (hlm. 1858) mencantumkan Ronao & Cho (2016) [14] sebagai `128 features` *(padahal 128 adalah panjang window; perlu cek full text Ronao 2016 bila kelak dirujuk)*.

---

## 3. Prathama, Milliaan, & Ghandy (2026) — Hybrid Deep Learning pada HARTH v2.0

### Metadata Bibliografi
- **Penulis:** Aditya Heru Prathama, Joy Milliaan, Ghandy (Calvin Institute of Technology, Jakarta, Indonesia)
- **Judul:** *Hybrid Deep Learning Models for Free-Living Imbalanced Human Activity Recognition: Comparative Study*
- **Jurnal:** *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi)*, Vol. 10, No. 2, April 2026, **hlm. 289–297** (PDF hal. 1–9), e-ISSN `2580-0760`, diterbitkan oleh Ikatan Ahli Informatika Indonesia (IAII).
- **DOI:** `10.29207/resti.v10i2.6936` (terverifikasi dari halaman artikel & header PDF).
- **Riwayat:** Received Jul 9, 2025; Accepted Mar 3, 2026; Available Online Apr 6, 2026. CC BY 4.0.
- **Sumber Full Text:** File lokal workspace `papers/Prathama_2026.pdf` (9 halaman, 714.964 byte, SHA-256 `E5121C528A563FB6C8B71673FFF74CC2A8ADCD5C1C07404BA6A2CB66115FE369`; diverifikasi ulang halaman 6 / hlm. 294 sebelum Tahap 8).

### Analisis Lengkap (dengan Nomor Halaman Jurnal / PDF)

> **PERINGATAN KRITIS:** **HARTH v2.0 dan UCI HAR v1.0 adalah dua dataset yang sepenuhnya berbeda** (berbeda sensor, jumlah kanal, posisi pemasangan, jumlah subjek, jumlah kelas, kondisi perekaman, tingkat class imbalance, dan protokol split). Hasil numerik keduanya **tidak boleh** dibandingkan seolah menggunakan protokol identik.

| Aspek | Temuan dari Full Text (Fakta Paper) | Halaman (Jurnal / PDF) |
| --- | --- | --- |
| **HARTH v2.0** | Dikembangkan di NTNU (rilis v1.0 tahun 2021: 22 subjek, 12 kelas; rilis **v2.0 akhir 2024**: tambah 9 subjek & 3 kelas → **31 subjek**, **15 kelas**). Dua accelerometer 3-axis **Axivity AX3** di **lower back & right thigh** pada **50 Hz** (6 kanal, **tanpa gyroscope**). Anotasi profesional dari kamera dada (*chest-mounted camera*). | hlm. 290, 292 / PDF hal. 2, 4 |
| **Free-living & class imbalance** | Perekaman ~2 jam/subjek di lingkungan *free-living* (total `Figure 4` = **2.774,2 menit / 46,24 jam**). Imbalance ekstrem: `sitting (#7)` **1.095,6 mnt (39,49%)**, `walking (#1)` 572,3 mnt, `standing (#6)` 420,2 mnt, `lying (#8)` 196,0 mnt, `cycling sit (#13)` 170,4 mnt, `running (#2)` 115,2 mnt, `shuffling (#3)` 105,6 mnt, `stairs asc (#4)` 31,7 mnt, `stairs desc (#5)` 29,3 mnt, `cycling stand (#14)` 18,7 mnt, `cycling sit inact (#130)` 13,9 mnt, `cycling stand inact (#140)` 2,6 mnt, `#10` 1,8 mnt, `#11` 0,6 mnt, **`#17` 0,3 mnt (0,0108%)** — rasio maks:min = **3.652:1**. Kelas `#10, #11, #17` tidak memiliki deskripsi resmi. Tanpa augmentasi. | hlm. 292–293 / PDF hal. 4–5 |
| **Preprocessing & split** | Sliding window **128 time steps (2,56 detik), overlap 50%** → **129.996 sampel**. Split **80:10:10 stratified ratio** (train/val/test). Z-score normalization di-fit di train lalu diterapkan ke val dan test. | hlm. 292 / PDF hal. 4 |
| **Hybrid Deep Learning Models** | **Model A** (*1DCNN-ResBLSTM-Attention*, `286.903` params, Nadam): 4 blok 1DCNN + Residual Bidirectional LSTM + LayerNorm + Attention. **Model B** (*AM-DLFC*, `294.923` params, Adam): STFT spectrogram `8×129×6` + 6 blok Conv2D-CBAM. **Model C** (*Time-Reversal-1DCNN-ResLSTM-Attention*, `195.127` params, Nadam): 2 cabang paralel 1DCNN (urutan asli & dibalik) + ResLSTM + Attention. Seluruh model dilatih max 150 epoch, batch 64, LR `0.001`, cross-entropy. | hlm. 290–294 / PDF hal. 2–6 |
| **Soft labeling & transitional uncertainty** | *Hard labeling* (one-hot) vs *soft labeling* (distribusi probabilitas kelas untuk menangkap ketidakpastian transisi di dalam window). Perubahan **Soft − Hard** terverifikasi langsung pada `Table 1` (PDF lokal hlm. 294): **Accuracy** naik di ketiga model (A: `95,88% → 96,21%`, `+0,33 pp`; B: `90,34% → 90,63%`, `+0,29 pp`; C: `95,20% → 95,58%`, `+0,38 pp`). **Macro F1** naik pada Model A (`85,89% → 88,17%`, `+2,28 pp`) dan Model C (`82,49% → 85,05%`, `+2,56 pp`), namun **turun pada Model B (`Hard = 66,81% → Soft = 63,11%`, `−3,70 pp`)** *(konsisten dengan harmonik mean: Hard `Prec 67,05% / Rec 66,83%`, Soft `Prec 65,47% / Rec 62,30%`)*. **Macro Precision** turun pada Model B (`67,05% → 65,47%`, `−1,58 pp`) dan Model C (`86,50% → 84,70%`, `−1,80 pp`), dan **Macro Recall** turun pada Model B (`66,83% → 62,30%`, `−4,53 pp`) namun naik pada Model A (`87,25% → 90,35%`, `+3,10 pp`) dan C (`80,36% → 86,53%`, `+6,17 pp`). | hlm. 293–294 / PDF hal. 5–6 |
| **Temporal context & error patterns** | `walking (#1)`, `shuffling (#3)`, dan `standing (#6)` paling sering tertukar lintas semua model (transisi cepat hingga 60 ms). Kelas langka `#10, #11, #17, #140` sangat tidak stabil (precision `#17` Model A turun hingga 50%; Model B gagal mengenali `#11` dan `#17`). Sebaliknya, `sitting (#7)` sangat akurat pada Model A (`5.129/5.135` di `Figure 5`, 0 salah ke `standing`) — *interpretasi:* keberadaan sensor di **paha kanan (*right thigh*)** secara fisik memisahkan orientasi duduk vs berdiri. | hlm. 294–295 / PDF hal. 6–7 |
| **Macro F1 & Weighted F1 (`Table 1`, Soft)** | Model A: Acc **96,21%**, F1(M) **88,17%**, F1(W) **96,08%**. Model B: Acc **90,63%**, F1(M) **63,11%**, F1(W) **90,49%**. Model C: Acc **95,58%**, F1(M) **85,05%**, F1(W) **95,53%**. | hlm. 294 / PDF hal. 6 |
| **Computational complexity** | Model A **286.903** parameter (+47,03% dibanding Model C `195.127`), namun selisih akurasi hanya +0,63 pp dan Macro F1 +3,12 pp. Model B paling besar (**294.923** parameter) namun performa terendah. Hardware eksperimen: Core i5-13400, 64 GB RAM, RTX 4070. | hlm. 293–295 / PDF hal. 5–7 |
| **Limitations** | Windowing mencampur perilaku transisi; ambiguitas intrinsik sinyal pada aktivitas mirip; ketidakstabilan batas keputusan pada kelas minoritas; keterbatasan spectrogram (Model B) dalam menangkap dinamika temporal halus. | hlm. 294–296 / PDF hal. 6–8 |

### Temuan Audit Metodologi Kritis pada Prathama et al. (2026)
1. **RISIKO TINGGI DATA LEAKAGE (`80:10:10 stratified split` pada window overlap 50%)** *(fakta + interpretasi)*:
   - *Fakta (hlm. 292):* Paper melakukan segmentasi sliding window **overlap 50%** terlebih dahulu, baru kemudian membagi data secara **80:10:10 stratified** (bukan `GroupKFold`/LOSO berbasis subjek).
   - *Interpretasi:* Window bersebelahan dari subjek dan rekaman yang sama memiliki tumpang tindih 50% sampel sinyal; pemisahan stratified acak berpotensi besar membocorkan subjek dan potongan sinyal identik antara train, val, dan test sehingga berisiko menggelembungkan skor performa dibanding evaluasi *subject-disjoint*.
2. **Nuansa klaim soft labeling** *(fakta)*: Abstrak & kesimpulan menyebut soft labeling meningkatkan performa secara konsisten; pada kenyataannya konsistensi itu hanya berlaku pada **Accuracy** dan **Weighted F1**, sedangkan **Macro F1 Model B turun 3,70 pp** (`66,81% → 63,11%`) dan **Macro Precision Model C turun 1,80 pp** (`86,50% → 84,70%`).
3. **Detail formula soft labeling tidak dirinci** *(belum terverifikasi)*: Paper tidak mencantumkan rumus matematis/proporsi pembuatan label probabilistik dari transisi window.
4. **Inkonsistensi kecil** *(fakta)*:
   - `Table 1` (hlm. 294) mencatat Model A Soft `F1 (W) = 96,08%`, sedangkan narasi hlm. 295 menulis `96,06%`.
   - Bagian 2.5 (hlm. 293) menyatakan kondisi eksperimen identik tanpa perbedaan setting optimisasi, namun Model A & C memakai **Nadam** sedangkan Model B memakai **Adam** (dan input spectrogram berbeda dari raw time-series).
   - Jumlah baris pada `Figure 5–7` sedikit berbeda antar-model untuk beberapa kelas (mis. kelas `#17`: 1 sampel di Fig 5–6 vs 2 sampel di Fig 7; kelas `#1`: 2.705 vs 2.706; kelas `#2`: 538, 536, 540). Penyebab *belum terverifikasi*.

---

## 4. Analisis Perbandingan Ketiga Paper

| Dimensi | Anguita et al. (2013) | Minarno et al. (2021) | Prathama et al. (2026) |
| --- | --- | --- | --- |
| **Dataset** | UCI HAR v1.0 (laboratorium terkontrol / semi-naturalistik) | UCI HAR v1.0 *(dengan selisih jumlah `Table 2` & `Figure 2` transisi)* | **HARTH v2.0** (free-living — **dataset berbeda!**) |
| **Sensor** | 1 smartphone (Samsung Galaxy S II) di pinggang: triaxial accelerometer + gyroscope (50 Hz, 9 kanal sinyal inersia) | Sama (UCI HAR), input 9 kanal × 128 langkah | 2× accelerometer triaksial Axivity AX3 di **paha kanan & punggung bawah** (50 Hz, 6 kanal, **tanpa gyroscope**) |
| **Subjects** | 30 sukarelawan (usia 19–48 th) | 30 sukarelawan (UCI HAR) | 31 subjek |
| **Activities** | 6 kelas relatif seimbang (10.299 window) | 6 kelas dipisah 2 grup SA (3) & DA (3) | **15 kelas** sangat timpang (rasio 3.652:1; 129.996 window) |
| **Features** | **561 engineered features** (time & frequency domain) | **Raw inertial signals** `(128, 9)` (bukan 561 fitur) | Raw 6-axis time-series `(128, 6)` (Model A, C) & STFT spectrogram `8×129×6` (Model B) |
| **Algorithms** | Multiclass SVM (OVA, Gaussian kernel) | Divide & Conquer 1D-CNN (SA/DA terpisah) | Hybrid DL: `1DCNN-ResBLSTM-Attention` (A), `AM-DLFC/CBAM` (B), `Time-Reversal-1DCNN-ResLSTM-Attention` (C) |
| **Evaluation** | 10-fold CV (grouped/tidak tidak dirinci) + **official test set** (2.947, 9 subjek disjoint) | 100 random trials; istilah `"validation data"` ambigu (2.947 sampel di `Table 5`) | **80:10:10 stratified split** pada window overlap 50% (bukan subject-grouped!) |
| **Results** | Test Acc **96,37%** (tercetak 96%); Recall **`SITTING` = 87,98%** (terendah) | `"Val"` Acc **97,01%** (tercetak 97%); `SITTING` 94,07% baris / **93,69% kolom** (`y_test`) | Model A (Soft): Acc **96,21%**, **Macro F1 88,17%**; Model C: Acc 95,58%, Macro F1 85,05%; Model B: Acc 90,63%, Macro F1 63,11% |
| **Strengths** | Paper primer dataset; protokol akuisisi jelas; evaluasi `official test set` terpisah subjek; jujur menyoroti kelemahan `SITTING` vs `STANDING` | Menekankan pemisahan karakteristik sinyal dinamis vs statis; memakai raw inertial signals tanpa feature engineering manual | Evaluasi komprehensif imbalance (**Macro F1**, per-class), kompleksitas parameter vs performa, eksplorasi *soft labeling* & konteks temporal |
| **Limitations** | DOI tidak tercetak; detail grouping 10-fold CV tidak disebut; hanya menguji 1 model (SVM); tanpa metrik Macro F1 eksplisit | Selisih `Table 2`; indikasi kuat transposisi `Table 5`; risiko tuning di test set; salah kutip `[22]`; typo eq. (3) & inkonsistensi Fig. 2/Fig. 6 | **Risiko kebocoran window overlap & subjek** (80:10:10 stratified); formula soft label tak dirinci; klaim soft label tak menyoroti turunnya F1(M) Model B; beda optimizer A/C vs B |
| **Relevance ke Proyek Ini** | **Tinggi (rujukan utama):** sumber dataset, baseline benchmark resmi (96,37%), dan dasar perhatian khusus pada kelas `SITTING` | **Sedang (pembanding konseptual saja):** menginspirasi hipotesis pemisahan statis/dinamis (atau hierarchical classifier) & potensi eksperimen 1D-CNN raw signals; **jangan** tiru protokol validasinya | **Sedang (pembanding metodologis):** menegaskan pentingnya **Macro F1**, pelaporan biaya komputasi/kompleksitas, serta keterbatasan validitas *reminder* berbasis dataset lab vs *free-living* (dan kenapa sensor pinggang sulit membedakan duduk/berdiri dibanding sensor paha) |
