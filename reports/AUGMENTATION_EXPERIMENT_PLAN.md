# AUGMENTATION_EXPERIMENT_PLAN.md — Rencana Keputusan & Protokol Augmentasi

**Tahap:** Tahap 3.5 — Data Augmentation Feasibility Study  
**Tanggal:** 25 Desember 2026  
**Keterkaitan:** Melengkapi `EXPERIMENT_DESIGN.md` sebelum masuk ke Tahap 5 (Algorithm Research & Model Selection).

---

## 1. Status Penggunaan Augmentasi per Track Eksperimen

| Track Eksperimen | Status Augmentasi Default | Opsi Ablasi Terbatas (Jika Diperlukan di Tahap 7) | Alasan Berbasis Bukti (`AUGMENTATION_FEASIBILITY.md`) |
| --- | --- | --- | --- |
| **Track A** (Direct 6-class, 561 fitur) | **Tidak dipakai** (`A_Baseline`) | Uji sensitivitas `class_weight='balanced'` (non-sintetis) atau `B_RandomOS` khusus bila error `WALKING_DOWNSTAIRS`/`SITTING` menonjol | IR `1,427:1` hampir seimbang; SMOTE/ROS menurunkan RF dan tidak signifikan pada LogReg (`p = 0,1875–0,625`). |
| **Track B** (Hierarchical Static/Dynamic) | **Tidak dipakai** | `class_weight='balanced'` pada Stage 2a (`SITTING`/`STANDING`/`LAYING`) bila recall `SITTING` tertinggal | Ketiga kelas statis sangat seimbang (`1.286` vs `1.374` vs `1.407`, IR `1,09:1`). |
| **Track C** (Feature Selection / PCA / Ablation) | **Tidak dipakai** | — | Menjaga variabel kontrol bersih saat menguji pengaruh fitur & sensor. |
| **Track D** (Ensemble Learning) | **Tidak dipakai** | — | Meta-learning berbasis OOF harus mencerminkan distribusi asli antar-subjek. |
| **Track E** (Opsional: Raw Signal 1D-CNN `128×9`) | **Tidak dipakai sebagai baseline CNN** | Ablasi terkontrol terpisah di CV: (1) *Jittering* sangat ringan (`σ ≤ 0,01 × ch_std`), (2) *Time Warping* ringan (`σ ≤ 0,10`), (3) *Magnitude Warping* hanya pada `body_acc` (bukan `total_acc`). **Dilarang:** rotasi 3D `≥15°`, *scaling* global pada `total_acc`. | Sudut centroid `SITTING vs STANDING` hanya `20,87°`; rotasi `15°–90°` membalik `18,1%–82,0%` orientasi `SITTING`. |

---

## 2. Guardrail Wajib Apabila Ablasi Augmentasi Dijalankan Nanti

1. **Hanya pada training fold:** Lakukan split `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` terlebih dahulu; **jangan pernah** mengaugmentasi validation fold maupun official test set.
2. **Parameter & seed tercatat:** Catat `seed`, nilai `sigma`/`k`/`knots`, kanal yang dikenai transformasi, dan jumlah sampel sintetis yang ditambahkan per kelas per fold.
3. **Batas ekspansi sintetis:** Jangan memperbesar kelas melampaui rasio `1:1` terhadap kelas mayoritas fold (hindari oversampling berlebihan).
4. **Kriteria penerimaan ketat:** Augmentasi hanya boleh diadopsi ke model final jika menaikkan **Macro F1** dan/atau **`SITTING` Recall** secara konsisten di **≥4/5 fold** tanpa mengorbankan precision `SITTING` atau stabilitas antar-subjek.
5. **Larangan kebocoran:** Pastikan setiap sampel sintetis tetap berada di fold training tempat sampel sumbernya berasal (tidak pernah berbagi subjek antar training dan validation).
