# DATASET_AUDIT.md — Audit Dataset UCI HAR Using Smartphones v1.0

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 1 — Workspace, Dataset, and Literature Audit  
**Tanggal Audit:** 25 Desember 2026  
**Catatan Ruang Lingkup:** Tidak ada preprocessing maupun pelatihan model yang dilakukan pada tahap ini. Audit dijalankan secara read-only menggunakan PowerShell terhadap file asli (Python belum terpasang).

---

## 1. Status Ekstraksi & Path Dataset

- **File ZIP:** Tidak ada file `.zip` di workspace. Dataset sudah berada dalam kondisi terekstrak.
- **Path root dataset aktual (bersarang dua kali):**  
  `dataset/UCI_HAR/`
- **File yang wajib diabaikan saat data loading:** `.DS_Store` (1 file) dan seluruh folder `dataset/UCI HAR Dataset/__MACOSX/` (34 file).

---

## 2. Kelengkapan File Wajib

| Komponen Wajib | Status | Lokasi Relatif dari Root Dataset |
| --- | --- | --- |
| `README.txt` | Lengkap (82 baris, 6.304 byte) | `README.txt` (identik SHA-256 dengan `UCI HAR Dataset.names`) |
| `features.txt` | Lengkap (561 baris, 15.785 byte) | `features.txt` |
| `features_info.txt` | Lengkap (59 baris, 2.809 byte) | `features_info.txt` |
| `activity_labels.txt` | Lengkap (6 baris, 80 byte) | `activity_labels.txt` |
| `X_train.txt` | Lengkap (`7.352 × 561`) | `train/X_train.txt` |
| `y_train.txt` | Lengkap (`7.352 × 1`) | `train/y_train.txt` |
| `subject_train.txt` | Lengkap (`7.352 × 1`) | `train/subject_train.txt` |
| `X_test.txt` | Lengkap (`2.947 × 561`) | `test/X_test.txt` |
| `y_test.txt` | Lengkap (`2.947 × 1`) | `test/y_test.txt` |
| `subject_test.txt` | Lengkap (`2.947 × 1`) | `test/subject_test.txt` |
| `Inertial Signals` (train & test) | Lengkap (18 file: 9 train + 9 test) | `train/Inertial Signals/*.txt` & `test/Inertial Signals/*.txt` |

Total file inti: **28 file (282.554.634 byte / 269,47 MB)**.

---

## 3. Verifikasi Integritas Data & Dimensi

Hasil eksekusi audit langsung terhadap seluruh nilai numerik (10.299 × 561 = 5.777.739 nilai pada `X_train` + `X_test`) dan seluruh 18 file `Inertial Signals`:

| File / Subset | Baris | Kolom | Baris Jumlah Kolom Salah | Nilai Non-Numerik / NaN / Inf | Minimum | Maksimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train/X_train.txt` | 7.352 | 561 | 0 | 0 | -1 | 1 |
| `train/y_train.txt` | 7.352 | 1 | — | — | 1 | 6 |
| `train/subject_train.txt` | 7.352 | 1 | — | — | 1 | 30 |
| `test/X_test.txt` | 2.947 | 561 | 0 | 0 | -1 | 1 |
| `test/y_test.txt` | 2.947 | 1 | — | — | 1 | 6 |
| `test/subject_test.txt` | 2.947 | 1 | — | — | 2 | 24 |
| `train/Inertial Signals/*` (9 file) | 7.352 / file | 128 | — | *(dicek pada Tahap 3)* | — | — |
| `test/Inertial Signals/*` (9 file) | 2.947 / file | 128 | — | *(dicek pada Tahap 3)* | — | — |

*(Catatan: `Inertial Signals` telah diverifikasi dimensi baris dan jumlah kolom baris pertama = 128 untuk seluruh 18 file; pemeriksaan nilai non-finite penuh untuk 18 file sinyal mentah serta pemeriksaan baris duplikat identik pada `X` dijadwalkan di Tahap 3 menggunakan Python/NumPy.)*

---

## 4. Verifikasi Keaslian Dataset (Bukan Data Sintetis)

Bukti bahwa dataset di workspace adalah **UCI HAR Using Smartphones v1.0 asli** (Reyes-Ortiz, Anguita, Ghio, Oneto, & Parra, 2013):
1. **Header & metadata resmi** (`README.txt`, `features_info.txt`, `activity_labels.txt`) memuat deskripsi protokol 30 sukarelawan usia 19–48 tahun, Samsung Galaxy S II di pinggang, sampling 50 Hz, window 2,56 detik (overlap 50%), lisensi AS-IS non-komersial, dan sitasi wajib ESANN 2013.
2. **Kecocokan eksak jumlah kelas test set dengan paper original:** Distribusi `y_test.txt` aktual `[496, 471, 420, 491, 532, 537]` (total `2.947`) **identik 100%** dengan jumlah baris `Table 4` pada `papers/Anguita_2013.pdf` (hal. 441).
3. **Struktur dan anomali khas rilis resmi v1.0 hadir utuh:** 561 fitur dengan 84 nama duplikat `bandsEnergy()`, penamaan `fBodyBody*` (indeks 516–554), serta tanda kurung berlebih pada indeks 556 (`angle(tBodyAccJerkMean),gravityMean)`), ditambah 18 file `Inertial Signals` berukuran persis 15.071.600 byte (train) dan 6.041.350 byte (test).
4. **Fingerprint SHA-256** seluruh file inti dicatat di `SOURCE_INVENTORY.md` agar integritas sumber dapat diaudit ulang kapan saja.

---

## 5. Verifikasi Split Subjek (`subject_id`)

- **Train subjects (21/30 = 70,00% subjek; 7.352/10.299 = 71,39% window):**  
  `1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30`
- **Test subjects (9/30 = 30,00% subjek; 2.947/10.299 = 28,61% window):**  
  `2, 4, 9, 10, 12, 13, 18, 20, 24`
- **Tumpang tindih subjek (`overlap`):** **0 subjek**.

*Implikasi metodologi:*
- Official train/test split bersifat **subject-disjoint**.
- `subject_id` **dilarang** dijadikan fitur prediktif, tetapi **wajib** dipakai sebagai grup pada `StratifiedGroupKFold` / `GroupKFold` saat cross-validation di dalam `train`.

---

## 6. Distribusi Kelas Aktual (`activity_labels.txt` + `y_*.txt`)

| ID | Nama Kelas | Train | % Train | Test | % Test | Total | % Total |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `WALKING` | 1.226 | 16,68% | 496 | 16,83% | 1.722 | 16,72% |
| 2 | `WALKING_UPSTAIRS` | 1.073 | 14,59% | 471 | 15,98% | 1.544 | 14,99% |
| 3 | `WALKING_DOWNSTAIRS` | 986 | 13,41% | 420 | 14,25% | 1.406 | 13,65% |
| 4 | `SITTING` | 1.286 | 17,49% | 491 | 16,66% | 1.777 | 17,25% |
| 5 | `STANDING` | 1.374 | 18,69% | 532 | 18,05% | 1.906 | 18,51% |
| 6 | `LAYING` | 1.407 | 19,14% | 537 | 18,22% | 1.944 | 18,88% |
| — | **Total** | **7.352** | **100,00%** | **2.947** | **100,00%** | **10.299** | **100,00%** |

Distribusi enam kelas relatif seimbang (kelas terkecil `WALKING_DOWNSTAIRS` 13,65%, terbesar `LAYING` 18,88% — sangat berbeda dari ketimpangan ekstrem HARTH v2.0 sebesar 3.652:1 pada Prathama et al., 2026).

---

## 7. Struktur & Anomali Fitur (`features.txt` vs `features_info.txt`)

### 7.1 Komposisi 561 Fitur

- Time-domain 3-axial (`tBodyAcc`, `tGravityAcc`, `tBodyAccJerk`, `tBodyGyro`, `tBodyGyroJerk`): 5 × 40 = **200** (indeks 1–200)
- Time-domain magnitude (`tBodyAccMag`, `tGravityAccMag`, `tBodyAccJerkMag`, `tBodyGyroMag`, `tBodyGyroJerkMag`): 5 × 13 = **65** (indeks 201–265)
- Frequency-domain 3-axial (`fBodyAcc`, `fBodyAccJerk`, `fBodyGyro`): 3 × 79 = **237** (indeks 266–502)
- Frequency-domain magnitude (`fBodyAccMag`, `fBodyBodyAccJerkMag`, `fBodyBodyGyroMag`, `fBodyBodyGyroJerkMag`): 4 × 13 = **52** (indeks 503–554)
- Sudut antar-vektor (`angle(...)`): **7** (indeks 555–561)
- **Total:** **561** fitur.

### 7.2 Anomali Terverifikasi yang Wajib Ditangani pada Tahap 3–4

1. **84 nama fitur duplikat:** Terdapat `561` kolom tetapi hanya `477` nama unik (`42` grup nama, masing-masing muncul `3×` tanpa akhiran `-X`, `-Y`, `-Z`):
   - `fBodyAcc-bandsEnergy()-*` (indeks 303–344): 14 nama × 3 (28 ekstra).
   - `fBodyAccJerk-bandsEnergy()-*` (indeks 382–423): 14 nama × 3 (28 ekstra).
   - `fBodyGyro-bandsEnergy()-*` (indeks 461–502): 14 nama × 3 (28 ekstra).
   - *Rekomendasi (belum dieksekusi):* **Jangan** menghapus kolom hanya karena nama duplikat. Pada Tahap 3, verifikasi apakah nilai numeriknya berbeda antar-blok sumbu, lalu disambiguasi nama kolom dengan suffix indeks/sumbu saat loading.
2. **Typo `fBodyBody*`:** Indeks 516–554 menggunakan `fBodyBodyAccJerkMag`, `fBodyBodyGyroMag`, dan `fBodyBodyGyroJerkMag` (berbeda dari `features_info.txt` yang menulis tanpa pengulangan `Body`).
3. **Salah ketik tanda kurung:** Indeks 556 tertulis `angle(tBodyAccJerkMean),gravityMean)`.
4. **Pra-normalisasi global oleh pembuat dataset:** `README.txt` menyatakan seluruh 561 fitur sudah dinormalisasi dalam rentang `[-1, 1]`. Karena data vektor fitur mentah pra-normalisasi tidak disediakan, keterbatasan ini harus didokumentasikan secara jujur; seluruh scaling/transformasi tambahan pada proyek kita tetap harus dipasang di dalam `Pipeline` / training fold.
5. **Lisensi:** Penggunaan dataset wajib menyitir Anguita et al. (2013) dan dilarang untuk penggunaan komersial (`README.txt`).

---

## 8. Hal yang Belum Diperiksa (Dijadwalkan di Tahap 3 — EDA)

Sesuai instruksi ("Jangan melakukan preprocessing maupun training"), pemeriksaan berikut ditunda ke Tahap 3 setelah Python terpasang:
- Nilai numerik non-finite (`NaN`/`Inf`) penuh pada seluruh 18 file `Inertial Signals`.
- Deteksi baris duplikat identik pada `X_train` dan `X_test`.
- Pemeriksaan apakah nilai numerik pada 42 grup `bandsEnergy()` yang duplikat nama berbeda antar-blok.
- Distribusi kelas per subjek, fitur konstan/hampir konstan, multikolinearitas, serta pemetaan overlap sinyal antara `SITTING`, `STANDING`, dan `LAYING`.
