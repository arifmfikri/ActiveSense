# SOURCE_INVENTORY.md — Inventaris File Sumber Proyek HAR

**Proyek:** Deteksi Aktivitas Pengguna Smartphone Berbasis Sensor Accelerometer dan Gyroscope Menggunakan Machine Learning dengan Sistem Pengingat Aktivitas Fisik  
**Tahap:** Tahap 1 — Workspace, Dataset, and Literature Audit  
**Tanggal Verifikasi:** 25 Desember 2026  
**Integritas File Sumber:** Tidak ada file sumber asli yang diubah, dipindah, atau dihapus.

---

## 1. Status Item Utama yang Dicari

| Item yang Dicari | Status | Lokasi / Keterangan |
| --- | --- | --- |
| Dataset ZIP (`UCI HAR Dataset.zip` dsb.) | **Tidak ditemukan** | Tidak ada file `.zip`, `.tar`, `.gz`, `.7z`, atau `.rar` di workspace. Dataset sudah dalam kondisi terekstrak di `dataset/UCI_HAR/`. |
| Paper Anguita et al. (2013) | **Tersedia di `papers/`** | `papers/Anguita_2013.pdf` (6 halaman, 149.128 byte). |
| Paper Minarno et al. (2021) | **Tersedia di `papers/`** | `papers/Minarno_2021.pdf` (8 halaman, 676.221 byte). |
| Paper Prathama et al. (2026) | **Tersedia di `papers/`** | `papers/Prathama_2026.pdf` (9 halaman, 714.964 byte, identik SHA-256 dengan salinan open-access resmi *Jurnal RESTI* yang diaudit pada Tahap 1). |

---

## 2. Inventaris File Tata Kelola Proyek & Laporan

| Path Relatif | Format | Ukuran (byte) | Fungsi |
| --- | --- | ---: | --- |
| *(Standar metodologi)* | — | — | Kebijakan anti-leakage, reprodusibilitas, validasi `subject_id`, dan sitasi ilmiah terverifikasi diterapkan di seluruh kode & laporan (`README.md`). |
| `reports/01_workspace_dataset_paper_audit.md` | `.md` | 25.291 | Laporan audit awal sebelum instruksi formal Tahap 1 (tetap disimpan untuk reprodusibilitas). |

---

## 3. Inventaris File Literatur (PDF)

| Path / Sumber | Format | Ukuran (byte) | Hal. | SHA-256 | Fungsi |
| --- | --- | ---: | ---: | --- | --- |
| `papers/Anguita_2013.pdf` | `.pdf` | 149.128 | 6 | `F27F659D1387E2B23EC00855B1A7E26F32223B5257CAF261A5F7C47333A35E9F` | Paper original dataset UCI HAR (Anguita et al., ESANN 2013, hal. 437–442). |
| `papers/Minarno_2021.pdf` | `.pdf` | 676.221 | 8 | `B179E98D9B4D47F83FFF1FE0E10BA72757BD302E0861FF4D118729E52D0B3D3F` | Paper Divide & Conquer CNN (Minarno, Kusuma, & Kurniawan, TELKOMNIKA 2021, hal. 1857–1864). |
| `papers/Prathama_2026.pdf` | `.pdf` | 714.964 | 9 | `E5121C528A563FB6C8B71673FFF74CC2A8ADCD5C1C07404BA6A2CB66115FE369` | Paper perbandingan hybrid deep learning pada HARTH v2.0 (Prathama, Milliaan, & Ghandy, Jurnal RESTI 2026, hal. 289–297, DOI `10.29207/resti.v10i2.6936`). Salinan lokal di folder `papers/` terverifikasi identik SHA-256 terhadap PDF resmi *Jurnal RESTI*. |

---

## 4. Inventaris Dataset UCI HAR v1.0

Root aktual dataset (**bersarang dua kali**):  
`dataset/UCI_HAR/`

Total file inti dataset (tidak termasuk `.DS_Store` dan `__MACOSX/`): **28 file**, **282.554.634 byte (269,47 MB)**.

### 4.1 File Metadata & Referensi Dataset

| Path Relatif dari `dataset/` | Format | Ukuran (byte) | SHA-256 | Fungsi |
| --- | --- | ---: | --- | --- |
| `UCI HAR Dataset.names` | `.names` | 6.304 | `EAEE53F45825F349681A1A1B92A997A0082648F9B5BF93DDB3290CAEEDE4B3A8` | Deskripsi dataset UCI (identik byte-per-byte dengan `README.txt`). |
| `UCI HAR Dataset/UCI HAR Dataset/README.txt` | `.txt` | 6.304 | `EAEE53F45825F349681A1A1B92A997A0082648F9B5BF93DDB3290CAEEDE4B3A8` | Dokumentasi resmi eksperimen, format file, satuan, lisensi. |
| `UCI HAR Dataset/UCI HAR Dataset/activity_labels.txt` | `.txt` | 80 | `F6E6B292704438261F0283B2A82659AB0661447DC16520938BDF379ED1BF8DE0` | Pemetaan ID kelas (1–6) ke nama aktivitas. |
| `UCI HAR Dataset/UCI HAR Dataset/features.txt` | `.txt` | 15.785 | `B384889885B1C8680ECF250E0E605B4C79536CDF09CE9F2FA7225A3C6773B5C7` | Daftar 561 nama fitur (mengandung 84 nama duplikat; lihat `DATASET_AUDIT.md`). |
| `UCI HAR Dataset/UCI HAR Dataset/features_info.txt` | `.txt` | 2.809 | `5D7E7D1F204DCFBA846043029EF7A15A07C2B3711EE0A122DA031F5971B3B585` | Penjelasan sinyal dan fungsi ekstraksi fitur domain waktu/frekuensi. |

### 4.2 File Matriks Fitur, Label, dan Subjek

| Path Relatif dari Root Dataset | Format | Ukuran (byte) | SHA-256 | Fungsi |
| --- | --- | ---: | --- | --- |
| `train/X_train.txt` | `.txt` | 66.006.256 | `9C1246099C8D5463779EEC5A3845CC3898DF9D8C715441AB2A1232D4421FC42F` | Matriks fitur training (`7.352 × 561`). |
| `train/y_train.txt` | `.txt` | 14.704 | `415B3357E2E2D5E70A45C781947C6BDD80E0410A579D862EEDCD6BBCE3C694EF` | Label kelas training (`7.352 × 1`). |
| `train/subject_train.txt` | `.txt` | 20.152 | `66E1E2FBE9B396FA5155F531DC3348C803F503BE663E2318772D49947DB9153A` | ID subjek training (`7.352 × 1`, 21 subjek). Hanya untuk group-aware CV. |
| `test/X_test.txt` | `.txt` | 26.458.166 | `99035209ADD50D17650E847D8A4658D784A5707466EBB7C2DEB97C28E5250A78` | Matriks fitur official test set (`2.947 × 561`). Dikunci hingga final evaluation. |
| `test/y_test.txt` | `.txt` | 5.894 | `2A94CB53CA46B956C1B2AEBD4A09A72BADD8A8E9EA9CDFE9F31B3306A08666BB` | Label kelas official test set (`2.947 × 1`). |
| `test/subject_test.txt` | `.txt` | 7.934 | `63B8C577F4A85431C06BD87F6384608C90A9F72F05C7956DD21255DC63515C07` | ID subjek official test set (`2.947 × 1`, 9 subjek). |

### 4.3 File Sinyal Inersia Mentah (`Inertial Signals`)

**Train (`train/Inertial Signals/`, 9 file, masing-masing `7.352 × 128`, 15.071.600 byte):**
- `body_acc_x_train.txt`, `body_acc_y_train.txt`, `body_acc_z_train.txt` — akselerasi tubuh (unit: `g`).
- `body_gyro_x_train.txt`, `body_gyro_y_train.txt`, `body_gyro_z_train.txt` — kecepatan sudut giroskop (unit: `rad/s`).
- `total_acc_x_train.txt`, `total_acc_y_train.txt`, `total_acc_z_train.txt` — akselerasi total termasuk gravitasi (unit: `g`).

**Test (`test/Inertial Signals/`, 9 file, masing-masing `2.947 × 128`, 6.041.350 byte):**
- `body_acc_x_test.txt`, `body_acc_y_test.txt`, `body_acc_z_test.txt`
- `body_gyro_x_test.txt`, `body_gyro_y_test.txt`, `body_gyro_z_test.txt`
- `total_acc_x_test.txt`, `total_acc_y_test.txt`, `total_acc_z_test.txt`

### 4.4 Artefak Metadata macOS (Wajib Diabaikan)

| Path | Jumlah File | Total Ukuran (byte) | Fungsi / Tindakan |
| --- | ---: | ---: | --- |
| `.../UCI HAR Dataset/UCI HAR Dataset/.DS_Store` | 1 | 6.148 | Metadata Finder macOS — abaikan saat loading. |
| `.../UCI HAR Dataset/__MACOSX/**` | 34 | 7.957 | Metadata arsip zip macOS (`._*`) — abaikan saat loading. |

---

## 5. Lingkungan Sistem (Ringkasan)

- **OS:** Windows (PowerShell 5.1)
- **CPU / RAM / GPU:** AMD Ryzen 7 7445HS (6C/12T) / 15,26 GB RAM / NVIDIA GeForce RTX 3050 Laptop GPU (4.096 MiB VRAM, driver 573.05) + AMD Radeon 740M Graphics.
- **Ruang Disk:** `B:` 13,8 GB bebas; `C:` 165,26 GB bebas.
- **Python (diperbarui pasca-setup Tahap 3–8):** Python `3.15.3` (64-bit) terpasang di `.venv` (`requirements.txt` mencatat 10 paket utama terpin). Sisa ruang `B:` saat Pra-Tahap 8: ~`13,14 GB` (sebelum artefak akhir). *(Status saat Tahap 1: belum terpasang.)*
