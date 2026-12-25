# Laporan Audit Tahap 1 — Workspace, Dataset, Lingkungan Sistem, dan Literatur

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 1 — Workspace, Dataset, dan Paper Audit  
**Tanggal Audit:** 25 Desember 2026  
**Status File Sumber Asli:** Tidak ada file sumber asli yang diubah, dipindah, atau dihapus.

---

## 1. Ringkasan Eksekutif & Temuan Kritis

| Kategori | Status | Temuan Utama |
| --- | --- | --- |
| Dataset UCI HAR v1.0 | OK (dengan catatan struktur & nama fitur) | Utuh, 7.352 train + 2.947 test = 10.299 baris × 561 fitur, rentang tepat `[-1, 1]`, 0 nilai non-numerik/non-finite, 0 tumpang tindih subjek (21 train / 9 test). **Path bersarang dua kali** (`UCI HAR Dataset\UCI HAR Dataset\`) dan **84 kolom fitur duplikat nama** (42 grup `bandsEnergy()` × 3). |
| Paper Anguita et al. (2013) (`papers/Anguita_2013.pdf`) | OK | Tersedia lengkap (6 halaman), sudah dibaca full text; `Table 4` cocok 100% dengan jumlah kelas `y_test.txt` aktual. Tidak mencantumkan DOI di dalam PDF (hanya ISBN). |
| Paper Minarno et al. (2021) (`papers/Minarno_2021.pdf`) | OK (temuan audit metodologi kritis) | Tersedia lengkap (8 halaman), sudah dibaca full text. Ditemukan ketidaksesuaian jumlah sampel `Table 2` vs UCI HAR aktual, indikasi kuat transposisi label baris/kolom pada `Table 5`, ambiguitas penggunaan set evaluasi (`validation` vs `official test`), salah kutip referensi dataset (`[22]`), dan beberapa inkonsistensi figur/persamaan. |
| Paper Prathama et al. (2026) | **BLOCKING / HILANG** | **Tidak ditemukan di workspace.** Metadata, metodologi, DOI, dan hasil belum dapat diverifikasi. Wajib disediakan oleh pengguna sebelum dirujuk atau dianalisis. |
| Lingkungan Python | **BLOCKING / BELUM TERPASANG** | `python`/`python3` pada `PATH` hanya mengarah ke stub Microsoft Store; `py`, `conda`, `uv`, `jupyter` tidak ditemukan pada lokasi standar. Diperlukan instalasi Python + pembuatan virtual environment sebelum Tahap 3. |

---

## 2. Audit Workspace, Struktur File, dan Integritas Sumber

### 2.1 Struktur Workspace Saat Audit

```text
├── papers/Anguita_2013.pdf                                         (149.128 byte, 6 hal.)
├── papers/Minarno_2021.pdf                                         (676.221 byte, 8 hal.)
└── dataset/
    ├── UCI HAR Dataset.names                                    (6.304 byte; SHA-256 identik dengan README.txt)
    └── UCI HAR Dataset\
        ├── __MACOSX\                                            (34 file metadata macOS — abaikan saat loading)
        └── UCI HAR Dataset\                                     <-- Root aktual dataset
            ├── .DS_Store                                        (6.148 byte — abaikan)
            ├── README.txt                                       (6.304 byte)
            ├── activity_labels.txt                              (80 byte)
            ├── features.txt                                     (15.785 byte)
            ├── features_info.txt                                (2.809 byte)
            ├── train\
            │   ├── X_train.txt                                  (66.006.256 byte)
            │   ├── y_train.txt                                  (14.704 byte)
            │   ├── subject_train.txt                            (20.152 byte)
            │   └── Inertial Signals\                            (9 file × 15.071.600 byte)
            └── test\
                ├── X_test.txt                                   (26.458.166 byte)
                ├── y_test.txt                                   (5.894 byte)
                ├── subject_test.txt                             (7.934 byte)
                └── Inertial Signals\                            (9 file × 6.041.350 byte)
```

*Catatan:* Folder `src/`, `notebooks/`, `outputs/`, dan `models/` belum dibuat pada tahap audit ini agar tidak meninggalkan direktori kosong sebelum tahap implementasi dimulai.

### 2.2 Verifikasi Aturan Proyek

Audit ini dijalankan mengikuti pedoman integritas ilmiah, anti-leakage, reprodusibilitas, dan sitasi terverifikasi (arsip awal Tahap 1 sebelum penataan ulang menjadi struktur repositori `ActiveSense`).

### 2.3 Fingerprint SHA-256 File Sumber Asli

Dicatat untuk memastikan seluruh file sumber asli tetap utuh sepanjang proyek:

| File Relatif dari Root Workspace | SHA-256 |
| --- | --- |
| `papers/Anguita_2013.pdf` | `F27F659D1387E2B23EC00855B1A7E26F32223B5257CAF261A5F7C47333A35E9F` |
| `papers/Minarno_2021.pdf` | `B179E98D9B4D47F83FFF1FE0E10BA72757BD302E0861FF4D118729E52D0B3D3F` |
| `dataset/UCI HAR Dataset.names` | `EAEE53F45825F349681A1A1B92A997A0082648F9B5BF93DDB3290CAEEDE4B3A8` |
| `...\UCI HAR Dataset\UCI HAR Dataset\README.txt` | `EAEE53F45825F349681A1A1B92A997A0082648F9B5BF93DDB3290CAEEDE4B3A8` |
| `...\UCI HAR Dataset\UCI HAR Dataset\activity_labels.txt` | `F6E6B292704438261F0283B2A82659AB0661447DC16520938BDF379ED1BF8DE0` |
| `...\UCI HAR Dataset\UCI HAR Dataset\features.txt` | `B384889885B1C8680ECF250E0E605B4C79536CDF09CE9F2FA7225A3C6773B5C7` |
| `...\UCI HAR Dataset\UCI HAR Dataset\features_info.txt` | `5D7E7D1F204DCFBA846043029EF7A15A07C2B3711EE0A122DA031F5971B3B585` |
| `...\UCI HAR Dataset\UCI HAR Dataset\train\X_train.txt` | `9C1246099C8D5463779EEC5A3845CC3898DF9D8C715441AB2A1232D4421FC42F` |
| `...\UCI HAR Dataset\UCI HAR Dataset\train\y_train.txt` | `415B3357E2E2D5E70A45C781947C6BDD80E0410A579D862EEDCD6BBCE3C694EF` |
| `...\UCI HAR Dataset\UCI HAR Dataset\train\subject_train.txt` | `66E1E2FBE9B396FA5155F531DC3348C803F503BE663E2318772D49947DB9153A` |
| `...\UCI HAR Dataset\UCI HAR Dataset\test\X_test.txt` | `99035209ADD50D17650E847D8A4658D784A5707466EBB7C2DEB97C28E5250A78` |
| `...\UCI HAR Dataset\UCI HAR Dataset\test\y_test.txt` | `2A94CB53CA46B956C1B2AEBD4A09A72BADD8A8E9EA9CDFE9F31B3306A08666BB` |
| `...\UCI HAR Dataset\UCI HAR Dataset\test\subject_test.txt` | `63B8C577F4A85431C06BD87F6384608C90A9F72F05C7956DD21255DC63515C07` |

*(Catatan: `UCI HAR Dataset.names` identik byte-per-byte dengan `README.txt`.)*

---

## 3. Audit Sistem & Lingkungan Python

### 3.1 Spesifikasi Perangkat Keras & OS

- **OS:** Windows (PowerShell 5.1)
- **CPU:** AMD Ryzen 7 7445HS w/ Radeon 740M Graphics (6 cores, 12 logical processors)
- **RAM:** 15,26 GB
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4.096 MiB VRAM, driver 573.05) + AMD Radeon 740M Graphics (integrated)
- **Ruang Disk:**
  - Drive `B:` — 6,2 GB terpakai, **13,8 GB bebas**
  - Drive `C:` — 132,21 GB terpakai, **165,26 GB bebas**

### 3.2 Status Runtime & Tooling

- **Python:** **Belum terpasang** (atau belum terdaftar di `PATH`/Registry/lokasi standar). Stub `python.exe` pada alias Microsoft Store (`WindowsApps`) mengembalikan `"Python was not found"`.
- **Tool lain yang diperiksa:** `py`, `conda`, `miniforge`, `mambaforge`, `uv`, `jupyter` tidak ditemukan; `winget`, `git`, `wsl`, `node` tersedia.
- **Implikasi:** Sebelum Tahap 3 (Data Loading & EDA), perlu memasang Python (mis. Python 3.11 atau 3.12 via `winget` atau `uv`) dan membuat virtual environment (`.venv`). Karena ruang bebas drive proyek hanya **13,8 GB**, paket ML tabular (`numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `matplotlib`, `seaborn`, `jupyter`) masih aman di `.venv`, namun pemasangan PyTorch berakselerasi CUDA (~2,5–4 GB+) perlu dipertimbangkan cermat terhadap sisa ruang disk (atau hanya dipasang bila eksperimen deep learning raw-signal benar-benar dipilih pada Tahap 5).

---

## 4. Audit Dataset — UCI Human Activity Recognition Using Smartphones v1.0

Seluruh angka berikut berasal langsung dari eksekusi skrip audit PowerShell terhadap file di:  
`dataset/UCI_HAR/`

### 4.1 Dimensi, Integritas Numerik, dan Rentang Nilai

| Subset / File | Baris | Kolom | Baris Kolom Salah | Nilai Non-Numerik / NaN / Inf | Rentang Nilai |
| --- | --- | --- | --- | --- | --- |
| `train/X_train.txt` | 7.352 | 561 | 0 | 0 | `[-1, 1]` |
| `train/y_train.txt` | 7.352 | 1 | — | — | Label `{1..6}` |
| `train/subject_train.txt` | 7.352 | 1 | — | — | 21 subjek |
| `test/X_test.txt` | 2.947 | 561 | 0 | 0 | `[-1, 1]` |
| `test/y_test.txt` | 2.947 | 1 | — | — | Label `{1..6}` |
| `test/subject_test.txt` | 2.947 | 1 | — | — | 9 subjek |
| **Total** | **10.299** | **561** | **0** | **0** | — |

Seluruh **18 file `Inertial Signals`** (9 di `train\`, 9 di `test\`) terverifikasi hadir dan selaras dimensinya:
- `body_acc_{x,y,z}_train.txt`, `body_gyro_{x,y,z}_train.txt`, `total_acc_{x,y,z}_train.txt`: masing-masing **7.352 baris × 128 kolom**.
- `body_acc_{x,y,z}_test.txt`, `body_gyro_{x,y,z}_test.txt`, `total_acc_{x,y,z}_test.txt`: masing-masing **2.947 baris × 128 kolom**.
*(Satuan sesuai `README.txt`: akselerasi dalam `g` = 9,80665 m/s², giroskop dalam `rad/s`, sampling 50 Hz, window 2,56 detik, overlap 50% = 128 pembacaan/window.)*

### 4.2 Verifikasi Subject Split (Anti Data Leakage)

- **Train subjects (21 dari 30 = 70,00% subjek; 71,39% window):**  
  `1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30`
- **Test subjects (9 dari 30 = 30,00% subjek; 28,61% window):**  
  `2, 4, 9, 10, 12, 13, 18, 20, 24`
- **Tumpang tindih subjek (`overlap`):** **0** (terverifikasi terpisah berdasarkan subjek).
- **Catatan metodologi:** `subject_id` **tidak boleh** dipakai sebagai fitur prediktif, tetapi **wajib** dipakai sebagai parameter grup pada cross-validation (mis. `StratifiedGroupKFold` / `GroupKFold`) di dalam training set.

### 4.3 Distribusi Kelas Aktual (`activity_labels.txt` + `y_*.txt`)

| ID | Aktivitas | Train | % Train | Test | % Test | Total | % Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `WALKING` | 1.226 | 16,68% | 496 | 16,83% | 1.722 | 16,72% |
| 2 | `WALKING_UPSTAIRS` | 1.073 | 14,59% | 471 | 15,98% | 1.544 | 14,99% |
| 3 | `WALKING_DOWNSTAIRS` | 986 | 13,41% | 420 | 14,25% | 1.406 | 13,65% |
| 4 | `SITTING` | 1.286 | 17,49% | 491 | 16,66% | 1.777 | 17,25% |
| 5 | `STANDING` | 1.374 | 18,69% | 532 | 18,05% | 1.906 | 18,51% |
| 6 | `LAYING` | 1.407 | 19,14% | 537 | 18,22% | 1.944 | 18,88% |
| — | **Total** | **7.352** | **100,00%** | **2.947** | **100,00%** | **10.299** | **100,00%** |

*(Distribusi relatif seimbang; `WALKING_DOWNSTAIRS` terkecil [13,65%] dan `LAYING` terbesar [18,88%]. Catatan: pemeriksaan baris duplikat identik pada `X` serta outlier dan overlap antar-window akan dilakukan pada Tahap 3 — EDA.)*

### 4.4 Audit Struktur & Anomali Nama Fitur (`features.txt`)

Komposisi 561 fitur (selaras dengan `features_info.txt`):
- Time-domain 3-axial (`tBodyAcc`, `tGravityAcc`, `tBodyAccJerk`, `tBodyGyro`, `tBodyGyroJerk`): 5 × 40 = **200**
- Time-domain magnitude (`tBodyAccMag`, `tGravityAccMag`, `tBodyAccJerkMag`, `tBodyGyroMag`, `tBodyGyroJerkMag`): 5 × 13 = **65**
- Frequency-domain 3-axial (`fBodyAcc`, `fBodyAccJerk`, `fBodyGyro`): 3 × 79 = **237**
- Frequency-domain magnitude (`fBodyAccMag`, `fBodyBodyAccJerkMag`, `fBodyBodyGyroMag`, `fBodyBodyGyroJerkMag`): 4 × 13 = **52**
- Angle features (`angle(...)`): **7**
- **Total:** 200 + 65 + 237 + 52 + 7 = **561**

**Anomali terverifikasi di `features.txt` yang wajib ditangani saat data loading:**
1. **Nama fitur duplikat (84 kolom berlebih):** Total `561` fitur, hanya `477` nama unik, dengan **42 grup duplikat** (masing-masing muncul 3 kali tanpa akhiran sumbu `-X`, `-Y`, `-Z`):
   - `fBodyAcc-bandsEnergy()-*` (indeks 303–344): 14 nama × 3 = 42 kolom (28 ekstra).
   - `fBodyAccJerk-bandsEnergy()-*` (indeks 382–423): 14 nama × 3 = 42 kolom (28 ekstra).
   - `fBodyGyro-bandsEnergy()-*` (indeks 461–502): 14 nama × 3 = 42 kolom (28 ekstra).
   - *Tindakan untuk Tahap 3–4:* **Jangan** membuang kolom hanya berdasarkan nama; verifikasi dahulu di Tahap 3 apakah nilai numeriknya berbeda (diduga kuat merepresentasikan sumbu X, Y, Z) lalu disambiguasi dengan indeks/sumbu saat loading ke DataFrame.
2. **Inkonsistensi penamaan `BodyBody`:** Indeks 516–554 tertulis `fBodyBodyAccJerkMag-*`, `fBodyBodyGyroMag-*`, `fBodyBodyGyroJerkMag-*`, sedangkan `features_info.txt` menulis tanpa pengulangan `Body`.
3. **Salah ketik tanda kurung:** Indeks 556 tertulis `angle(tBodyAccJerkMean),gravityMean)` (tanda `)` berlebih).
4. **Catatan normalisasi awal dataset:** `README.txt` menyatakan fitur sudah dinormalisasi dalam rentang `[-1, 1]` oleh pembuat dataset. *Interpretasi risiko metodologis:* normalisasi global oleh penyedia dataset asli tidak dapat diulang terpisah karena data mentah pra-normalisasi vektor 561 fitur tidak disertakan; hal ini harus dicatat sebagai keterbatasan dataset asli, sementara seluruh preprocessing tambahan kita tetap dilakukan strictly di dalam `Pipeline` / training fold.

### 4.5 Lisensi & Penggunaan Dataset (`README.txt`)

- Wajib menyitir paper Anguita et al. (2013) [ESANN 2013].
- Didistribusikan *AS-IS*; penggunaan komersial dilarang (*"Any commercial use is prohibited."*).

---

## 5. Audit Literatur (Full-Text Review)

### 5.1 Anguita et al. (2013) — `papers/Anguita_2013.pdf`

**Metadata terverifikasi dari full text (6 halaman, hal. 437–442):**
- **Penulis:** Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, Jorge L. Reyes-Ortiz
- **Judul:** *A Public Domain Dataset for Human Activity Recognition Using Smartphones*
- **Publikasi:** *ESANN 2013 proceedings, European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning*, Bruges (Belgium), 24–26 April 2013, pp. 437–442, i6doc.com publ., ISBN `978-2-87419-081-0`.
- **URL di PDF:** `http://www.i6doc.com/en/livre/?GCOI=28001100131010`
- **DOI:** **Tidak tercantum di dalam PDF** (status DOI: *belum terverifikasi*, jangan dikarang).

**Fakta Paper:**
- 30 sukarelawan usia 19–48 tahun mengenakan Samsung Galaxy S II di pinggang; tiap subjek menjalankan protokol dua kali (percobaan 1: tetap di sisi kiri sabuk; percobaan 2: posisi pilihan pengguna), dengan jeda istirahat 5 detik antar aktivitas (`Table 1`, total 192 detik).
- Sampling rate 50 Hz; filter median + Butterworth low-pass orde 3 dengan cutoff 20 Hz; pemisahan gravitasi vs akselerasi tubuh menggunakan Butterworth low-pass cutoff 0,3 Hz; sliding window 2,56 detik dengan overlap 50% (128 sampel/window); FFT menghasilkan 17 sinyal (`Table 2`) dan 561 fitur (`Table 3`).
- Model baseline: Multiclass SVM (One-Vs-All, kernel Gaussian), hyperparameter dipilih lewat 10-fold CV.
- Hasil **official test set** (2.947 pola, `Table 4`, hal. 441): akurasi tercetak **96%** (hitung ulang eksak diagonal: **2.840 / 2.947 = 96,37%**).
  - `WALKING`: 492/496 (Recall 99,19%, Precision 95,72%; tercetak 99% / 96%)
  - `WALKING_UPSTAIRS`: 451/471 (Recall 95,75%, Precision 98,04%; tercetak 96% / 98%)
  - `WALKING_DOWNSTAIRS`: 410/420 (Recall 97,62%, Precision 98,80%; tercetak 98% / 99%)
  - **`SITTING`**: **432/491 (Recall 87,98% [tercetak 88%], Precision 96,86% [tercetak 97%])** — 57 salah diklasifikasikan sebagai `STANDING` dan 2 sebagai `WALKING_UPSTAIRS`.
  - `STANDING`: 518/532 (Recall 97,37%, Precision 90,09% [tercetak 97% / 90%]) — 14 salah sebagai `SITTING`.
  - `LAYING`: 537/537 (Recall 100,00%, Precision 100,00%).
- Paper secara eksplisit menyoroti `SITTING` sebagai kelas dengan recall terendah karena overlap dengan `STANDING`.

**Catatan Audit / Inkonsistensi Minor & Hal Belum Dirinci:**
- *Fakta:* `Table 1` mengulang label `Walk Downstairs (1)` dan `Walk Upstairs (2)` dua kali (salah penomoran minor).
- *Fakta:* Bagian 2.2 menulis *"70% of the data were selected for training and the remaining 30% for testing"*, sedangkan `README.txt` menulis lebih tepat *"70% of the volunteers"* (audit aktual mengonfirmasi 21/30 subjek = 70% subjek; 7.352/10.299 window = 71,39%).
- *Belum terverifikasi:* Paper tidak merinci apakah prosedur 10-fold CV untuk pemilihan hyperparameter SVM dilakukan berbasis grup subjek (`GroupKFold`) atau acak antar-window.

### 5.2 Minarno, Kusuma, & Kurniawan (2021) — `papers/Minarno_2021.pdf`

**Metadata terverifikasi dari full text (8 halaman, hal. 1857–1864):**
- **Penulis:** Agus Eko Minarno, Wahyu Andhyka Kusuma, Yoga Anggi Kurniawan (Universitas Muhammadiyah Malang)
- **Judul:** *Human activity recognition for static and dynamic activity using convolutional neural network*
- **Jurnal:** *TELKOMNIKA Telecommunication, Computing, Electronics and Control*, Vol. 19, No. 6, December 2021, pp. 1857–1864, ISSN `1693-6930`
- **DOI (tercetak di hal. 1857):** `10.12928/TELKOMNIKA.v19i6.20994`
- **Riwayat artikel:** Received Jul 15, 2020; Revised Jun 28, 2021; Accepted Jul 9, 2021.
- **Journal homepage:** `http://journal.uad.ac.id/index.php/TELKOMNIKA` *(nama resmi penerbit tidak dicetak eksplisit di header halaman 1; domain jurnal milik UAD — status string penerbit ditandai belum terverifikasi dari PDF).*

**Fakta Paper:**
- Menggunakan pendekatan *divide and conquer*: memisahkan klasifikasi aktivitas menjadi 2 kategori — *Static Activities* (SA: standing, sitting, laying) dan *Dynamic Activities* (DA: walking, walking upstairs, walking downstairs) — menggunakan CNN 1D dengan input shape `(128, 9)` (raw inertial signals 128 langkah × 9 kanal).
- Melakukan random hyperparameter search sebanyak 100 model (`Table 4`).
- Melaporkan: SA memperoleh akurasi 97% train / 96% "validation data"; DA memperoleh 100% train / 97,4% "validation data"; model gabungan memperoleh **98,3% train** dan **97% "validation data"**.
- `Table 5` (hal. 1862) melaporkan total **2.947** sampel dengan diagonal `494+447+420+460+501+537 = 2.859` (hitung ulang eksak: **2.859 / 2.947 = 97,01%**).
- `Table 6` membandingkan CNN usulan (97%) dengan angka studi Ronao & Cho (2016) [14] (`Convnet 93.75%`, `HCF+J48 82.62%`, dll.).

**Temuan Audit Metodologi Kritis (dipisahkan jelas antara fakta & interpretasi):**
1. **Ketidaksesuaian `Table 2` vs Dataset UCI HAR v1.0 aktual** *(fakta)*:
   - Train di `Table 2`: `1226 + 1073 + 987 + 1423 + 1413 + 1293 = 7.415` (+63 dibanding `7.352` aktual: `W.Down +1`, `Sitting +7`, `Standing +49`, `Laying +6`).
   - Test di `Table 2`: `496 + 471 + 420 + 556 + 545 + 508 = 2.996` (+49 dibanding `2.947` aktual: `Sitting +17`, `Standing +24`, `Laying +8`).
   - *Hipotesis / belum terverifikasi:* penyebab selisih ini (apakah versi dataset berbeda, salah ketik, atau penggabungan data lain) tidak dijelaskan di dalam paper.
2. **Transposisi baris/kolom pada `Table 5`** *(fakta numerik)*:
   - Jumlah **baris** `Table 5` (yang diberi label `Actual Class`): `[497, 449, 446, 489, 523, 543]` — **tidak cocok** dengan `y_test.txt`.
   - Jumlah **kolom** `Table 5` (yang diberi label `Predicted class`): `[496, 471, 420, 491, 532, 537]` — **cocok 100%** dengan jumlah kelas aktual `y_test.txt`!
   - *Interpretasi:* label baris (`Actual Class`) dan kolom (`Predicted class`) kemungkinan besar tertukar pada `Table 5`. Jika kolom adalah kelas aktual sebenarnya, maka **recall `SITTING` = 460/491 = 93,69%** (31 salah: 3 W, 2 WU, 22 St, 4 L), **recall `STANDING` = 501/532 = 94,17%**, dan **recall `WALKING_DOWNSTAIRS` = 420/420 = 100%** (precision `WD` = 420/446 = 94,17%).
3. **Risiko kebocoran test set / ambiguitas validation vs test** *(fakta + interpretasi)*:
   - *Fakta:* Paper menyebut evaluasi 100 kombinasi hyperparameter dan hasil akhir 97% sebagai `"validation data"`, namun tidak mendefinisikan split validation terpisah dari official test set, sementara `Table 5` berjumlah tepat `2.947` (ukuran official test set UCI HAR).
   - *Interpretasi (peringatan proyek):* Terdapat risiko tinggi bahwa *validation* dan *official test set* tercampur atau digunakan untuk tuning hyperparameter. Oleh karena itu, angka 97% Minarno et al. (2021) **tidak boleh** disamakan langsung dengan hasil pengujian ketat (*unseen held-out test set*) tanpa catatan protokol tersebut.
4. **Inkonsistensi internal & kutipan** *(fakta)*:
   - `Figure 2` (hal. 1860) menampilkan 6 kelas **transisi** (`Stand to sit`, `Sit to stand`, dst.) yang tidak ada pada UCI HAR v1.0 (berasal dari varian dataset lain seperti HAPT, *belum terverifikasi dari paper sumber*).
   - `Figure 6` (hal. 1863) berjudul *"SA and DA combined models"* tetapi diagram hanya menunjukkan `CNN 2Class` tunggal dengan output `Dense(2)` (klasifikasi biner).
   - `Persamaan (3)` (hal. 1861) salah cetak penyebut: `TPi+TPi+FNi+TNi` (seharusnya `TPi+FPi+FNi+TNi`).
   - `Table 4` (hal. 1861) menulis `Filter: 28, 32, 42` sedangkan narasi hal. 1861 menulis `(28, 43, or 42)`; juga terdapat salah ketik `Cgoice`, `Fided`, serta `kernel_regularizer l2: (0, 2)` / `0,3`.
   - `Conclusion` (hal. 1863) menyebut nilai Precision (`100%` untuk WD dan Laying, `94%` untuk Sitting dan Standing) sebagai `"accuracy"`.
   - `Reference [22]` yang dikutip untuk sumber dataset UCI HAR justru menunjuk paper klasifikasi nodul paru (*Zhang et al., 2019, arXiv:1901.00276*).
   - `Table 1` mencantumkan jumlah fitur Ronao & Cho (2016) [14] sebagai `128 features` *(catatan: 128 adalah panjang window; verifikasi full text Ronao & Cho 2016 diperlukan jika akan dirujuk — PDF tersebut tidak tersedia di workspace)*.

### 5.3 Prathama et al. (2026) — **TIDAK DITEMUKAN**

- **Status:** File PDF atau teks penuh untuk *Prathama et al. (2026)* **tidak ada di dalam workspace**.
- Sesuai prinsip integritas ilmiah dan sitasi terverifikasi: judul, penulis lengkap, nama jurnal, DOI, dataset, skema validasi, arsitektur model, dan angka metrik paper ini ditandai **belum terverifikasi** dan tidak boleh dikarang maupun dikutip sebelum file sumber disediakan.

---

## 6. Matriks Perbandingan Lintas Sumber

| Aspek | Dataset Aktual UCI HAR v1.0 | Anguita et al. (2013) | Minarno et al. (2021) | Prathama et al. (2026) |
| --- | --- | --- | --- | --- |
| Total train / test | 7.352 / 2.947 | Test = 2.947 (cocok) | Table 2: 7.415 / 2.996; Table 5: 2.947 | Belum terverifikasi |
| Subject-disjoint split | Ya (21 train / 9 test, overlap 0) | Disebut random 70/30 di paper; `README.txt` tegas berbasis subjek | Tidak dirinci secara eksplisit | Belum terverifikasi |
| Input fitur | 561 engineered + 9×128 raw signals | 561 engineered features | Raw signals `(128, 9)` | Belum terverifikasi |
| Skema validasi/tuning | — | 10-fold CV (tidak dirinci grouped/tidak) | 100 random trials; istilah "validation data" ambigu | Belum terverifikasi |
| Overall accuracy (hitung ulang) | — | **96,37%** (official test, tercetak 96%) | **97,01%** (Table 5, disebut "validation data") | Belum terverifikasi |
| Recall `SITTING` | — | **87,98%** (432/491, tercetak 88%) | 94,07% (baris) / **93,69%** (kolom = `y_test`) | Belum terverifikasi |
| Pola error utama `SITTING` | — | 57 → `STANDING`, 2 → `WU` | 29 atau 22 ↔ `STANDING` (tergantung transposisi) | Belum terverifikasi |

---

## 7. Rekomendasi & Prasyarat Sebelum Tahap Berikutnya

1. **Sediakan paper Prathama et al. (2026)** (letakkan PDF di workspace) apabila wajib diaudit dan dimasukkan ke tinjauan pustaka/pembandingan metode.
2. **Pemasangan Python & virtual environment:** Diperlukan sebelum Tahap 3 (EDA). Disarankan memasang Python 3.11/3.12 (via `winget` atau `uv`) dan menggunakan `.venv` di proyek; perhatikan sisa ruang disk drive `B:` (13,8 GB bebas) sebelum memutuskan instalasi pustaka besar seperti PyTorch CUDA.
3. **Prinsip teknis untuk tahap berikutnya (dicatat dari hasil audit):**
   - Gunakan path konfigurasi relatif terhadap root dataset aktual (`dataset/UCI_HAR/`).
   - Abaikan `__MACOSX` dan `.DS_Store`.
   - Tangani 84 nama fitur duplikat di `features.txt` secara hati-hati (verifikasi isi numerik terlebih dahulu pada Tahap 3, jangan drop berdasarkan nama).
   - Jangan menjadikan `subject_id` sebagai fitur; wajib gunakan `subject_id` sebagai grup pada CV (`StratifiedGroupKFold` / `GroupKFold`).
   - Jangan meniru ambiguitas validation/test Minarno et al. (2021): simpan `official test set` (2.947 baris, 9 subjek) **hanya** untuk Tahap 8 (Final Model Evaluation).
   - Evaluasi kelas `SITTING` secara eksplisit (recall, precision, F1, confusion matrix `SITTING` vs `STANDING`/`LAYING`) di seluruh eksperimen.
