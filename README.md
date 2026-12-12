# Klasifikasi Citra Mangrove — Tugas Besar PACD 2026

Repositori ini berisi seluruh *source code* eksperimen, dokumentasi konfigurasi, serta panduan menjalankan ulang (*reproducibility*) proyek **Pemrosesan dan Analisis Citra Digital (PACD) 2026** untuk tiga tugas utama pada citra mangrove:
1. **Identifikasi & Klasifikasi Tingkat Kematangan Buah Mangrove** (`1 Mentah` vs `2 Setengah Matang`).
2. **Klasifikasi Spesies Buah Mangrove** (*Rhizophora mucronata* vs *Rhizophora stylosa*).
3. **Klasifikasi Jenis Daun Mangrove** (*Bruguiera gymnorhiza*, *Lumnitzera racemosa*, *Rhizophora apiculata*, *Rhizophora mucronata*).

## Identitas Kelompok

| Nama | NIM |
| :--- | :---: |
| **Wan Guntar Alam Barus** | 231402060 |
| **Kenward Keene Hermanto** | 231402081 |
| **Jaysha Anbiya Harris** | 231402133 |

- **Repositori GitHub:** [https://github.com/KenwardKH/TubesPACD](https://github.com/KenwardKH/TubesPACD)

---

## Daftar Notebook Eksperimen Final

| Percobaan | File Notebook | Arsitektur & Pendekatan | Resolusi | GPU yang Digunakan |
| :--- | :--- | :--- | :---: | :--- |
| **Percobaan 1** | `ZoomMaxViT_Mangrove_Classification_updated.ipynb` | MaxViT-Tiny + SimAM + GeM + 2-Pass RoI-Zoom + Gated Color Fusion + Ablasi SSR & Benchmark Base | 224×224 | Google Colab **Tesla T4** (FP16 AMP) |
| **Percobaan 2** | `MViTv_SmallECA_Updated.ipynb` | MViTv2-Small + ECA (*Multi-Task Learning*) + Pencarian Hyperparameter & Ablasi ECA | 224×224 | Google Colab **Tesla T4** (FP16 AMP) |
| **Percobaan 3 (Utama — Pretrained)** | `MangroCoAt_DeiT_Mangrove_Classification_updated.ipynb` | Dual-Backbone CoAtNet-RMLP-2-384 + DeiT3-Base-384 + 30 fitur LZ-CGD (FiLM) + 5-Fold CV & Benchmark Base | 384×384 | Google Colab **NVIDIA L4** (Native BF16) / T4 (FP16) |
| **Percobaan 3 (Non-Pretrained / From-Scratch)** | `MangroCoAt_DeiT_Mangrove_Classification_non_pretrained.ipynb` | Arsitektur MangroCoAt-DeiT dilatih dari nol (`pretrained=False`), 3-Fold CV Kematangan & Benchmark Base | 384×384 | Google Colab **NVIDIA L4** (Native BF16) |

---

## Spesifikasi Sistem Training (Google Colab)

| Komponen | Percobaan 1 & 2 | Percobaan 3 (Pretrained & Non-Pretrained) |
| :--- | :--- | :--- |
| **Platform** | Google Colab | Google Colab |
| **GPU & VRAM** | NVIDIA Tesla T4 (14,56 GB VRAM) | NVIDIA L4 (22,03 GB VRAM) |
| **CPU & RAM** | 2 CPU Cores, 12,67 GB RAM | 12 CPU Cores, 52,96 GB RAM |
| **Presisi** | FP16 AMP | Native BF16 (otomatis FP16 pada T4) |
| **Software** | Python 3.13.18, PyTorch 2.14.1+cu130, OpenCV 4.14.0, `timm` 1.0.31 (Exp 1 & 3) / 1.0.15 (Exp 2), NumPy, Pandas, Scikit-learn, SciPy, Matplotlib, Seaborn |

---

## Prasyarat Umum (Google Colab)

1. Gunakan akun Google dengan akses **Google Drive** untuk menyimpan dataset.
2. Buka notebook di **Google Colab**, lalu pilih menu **Runtime → Change runtime type → Hardware accelerator: GPU (T4 untuk Percobaan 1–2, L4 untuk Percobaan 3)**.
3. Koneksi internet aktif diperlukan pada sel awal untuk mengunduh dependensi (`timm`, `opencv-python-headless`, `scikit-learn`, `seaborn`, `lxml`, dll.) dan bobot *pretrained* (untuk skenario *Pretrained*).

---

## 1. Cara Menjalankan Percobaan 1 (`ZoomMaxViT_Mangrove_Classification_updated.ipynb`)

### a. Struktur Folder Dataset
Unggah folder dataset asli ke Google Drive pada salah satu lokasi berikut (disarankan `/content/drive/MyDrive/PACD/Tubes/Dataset` atau `/content/drive/MyDrive/Dataset`):

```text
Dataset/
├── Dataset-20261121T115507Z-1-001/Dataset/   (atau langsung Dataset/)
│   ├── Training/
│   │   ├── 1 Mentah/          (+ file .xml Pascal VOC)
│   │   └── 2 Setengah Matang/ (+ file .xml Pascal VOC)
│   └── Testing/
│       ├── 1 Mentah/
│       ├── 2 Setengah Matang/
│       └── 3 Mendekati Matang/
├── 151402002_Apps/            (Dataset Spesies Buah: Mucronata & Stylosa)
│   ├── Data Latih/
│   └── Data Uji/
└── data/data/                 (Dataset Jenis Daun: 4 spesies + folder augmented/)
    ├── Bruguiera gymnorhiza/
    ├── Lumnitzera racemosa/
    ├── Rhizopora apiculata/
    └── Rhizopora mucronata/
```

### b. Langkah Menjalankan
1. Buka `ZoomMaxViT_Mangrove_Classification_updated.ipynb` di Google Colab dengan runtime **GPU Tesla T4 / L4**.
2. Klik **Runtime → Run all** (atau jalankan sel berurutan dari atas ke bawah) dan berikan izin *Mount Google Drive*.
3. Notebook akan otomatis menjalankan:
   - Instalasi pustaka dan pencatatan spesifikasi sistem.
   - Audit duplikasi MD5, penghapusan irisan *Train-Test*, deduplikasi internal *Testing*, serta perbaikan anomali `.xml`.
   - Pelatihan 3 model terpisah (`maxvit_tiny_tf_224.in1k` + SimAM + GeM + 2-Pass RoI-Zoom + Gated Color Fusion, 0% augmentasi, maks 30 epoch, *Early Stopping patience=7*, AdamW `2e-4` + LLRD `0.85`).
   - **Benchmark Base MaxViT polos (10 epoch) vs Modifikasi ZoomMaxViT** dan **Studi Ablasi SSR (`USE_SSR=False`)** pada Kematangan Buah.
4. **Output:** Kurva *loss/accuracy*, *confusion matrix*, visualisasi *bounding box*, tabel `TP/TN/FP/FN`, dan hasil ablasi tersimpan di `./outputs_zoommaxvit/`.

---

## 2. Cara Menjalankan Percobaan 2 (`MViTv_SmallECA_Updated.ipynb`)

### a. Struktur Folder Dataset
Letakkan dataset di Google Drive pada path **`My Drive/Colab Notebooks/Tugas Besar PACD/`** (sesuai variabel path di sel konfigurasi):

```text
Colab Notebooks/Tugas Besar PACD/
├── Deteksi Lokasi & Klasifikasi Kematangan Propagaul/
│   ├── Training/
│   │   ├── 1 Mentah/          (+ file .xml Pascal VOC)
│   │   └── 2 Setengah Matang/ (+ file .xml Pascal VOC)
│   └── Testing/
│       ├── 1 Mentah/
│       ├── 2 Setengah Matang/
│       └── 3 Mendekati Matang/
├── Klasifikasi Spesies Propagaul Mangrove/
│   ├── Data Latih/
│   └── Data Uji/
└── Klasifikasi Spesies Daun Mangrove/
    ├── Bruguiera gymnorhiza/
    ├── Lumnitzera racemosa/
    ├── Rhizopora apiculata/
    └── Rhizopora mucronata/
```

**Catatan dataset:**
- Dataset spesies propagul dibaca berdasarkan nama kelas `Mucronata` dan `Stylosa` pada nama folder/file.
- Anotasi *bounding box* kematangan menggunakan file `.xml` Pascal VOC dengan nama file yang sama seperti citra.
- Pada dataset daun, subfolder `augmented/` tidak digunakan; pembagian hanya dilakukan pada 825 citra asli.
- Kelas `3 Mendekati Matang` pada data uji kematangan tidak dimasukkan ke perhitungan metrik klasifikasi.

### b. Langkah Menjalankan
1. Susun folder dataset di Google Drive sesuai path `/content/drive/MyDrive/Colab Notebooks/Tugas Besar PACD/` (atau sesuaikan variabel path pada sel 1).
2. Buka `MViTv_SmallECA_Updated.ipynb` di Google Colab dengan runtime **GPU Tesla T4 / L4**.
3. Klik **Runtime → Run all** dan berikan izin *Mount Google Drive*.
4. Notebook akan otomatis menjalankan:
   - Instalasi pustaka (`timm==1.0.15`, `scikit-learn`, `seaborn`, `lxml`).
   - Audit duplikasi MD5 dan pembagian *Train/Val/Test* bersih.
   - Pencarian *hyperparameter* (6 kandidat, maks 6 epoch, *patience=3*) untuk `MViTv2-Small + ECA` dan `MViTv2-Small Baseline`.
   - Pelatihan akhir (*Joint Multi-Task Learning*, maks 25 epoch, *Early Stopping patience=5*, AdamW `lr_backbone=1e-5`, `lr_head=1e-4`, *batch size* 4, *grad_accum* 2) serta **studi ablasi 3 konfigurasi** (`pretrained_eca`, `pretrained_base`, dan `pretrained_base_ecahp`).
5. **Output:** Kurva pelatihan, *confusion matrix*, perbandingan waktu latih, dan tabel ringkasan ablasi (`ablation_summary.csv`) tersimpan di `/content/experiment_outputs/`.

---

## 3. Cara Menjalankan Percobaan 3 (`MangroCoAt_DeiT`)

Tersedia dua notebook untuk Percobaan Ketiga yang menggunakan struktur folder dataset yang sama dengan **Percobaan 1** (`/content/drive/MyDrive/PACD/Tubes/Dataset` atau `/content/drive/MyDrive/Dataset`):

### a. Model Utama — Pretrained (`MangroCoAt_DeiT_Mangrove_Classification_updated.ipynb`)
1. Buka `MangroCoAt_DeiT_Mangrove_Classification_updated.ipynb` di Google Colab dengan runtime **GPU L4** (Native BF16) atau **T4** (otomatis FP16 AMP).
2. Klik **Runtime → Run all** dan izinkan *Mount Google Drive*.
3. Notebook otomatis menjalankan:
   - Audit MD5 menyeluruh (menghapus duplikat internal latih/uji serta irisan *Train-Test* sehingga data uji 100% *unseen*: `n=301`, `272`, `124`).
   - Ekstraksi 30 fitur botani klasik (**LZ-CGD**) dan pelatihan *Dual-Backbone* (**CoAtNet-RMLP-2-384** + **DeiT3-Base-384** + **FiLM**, 0% augmentasi training), dengan *5-Fold Cross-Validation* pada Kematangan Buah (maks 22 epoch) dan 1-Fold pada Spesies Buah serta Jenis Daun (maks 18 epoch).
   - Kalibrasi *Out-of-Fold* (*Temperature Scaling* dan bobot `w_CoAtNet`), evaluasi data uji, serta **Benchmark Base CoAtNet & Base DeiT3 polos (10 epoch) vs Modifikasi**.
4. **Output:** Kurva pelatihan, *confusion matrix*, tabel `TP/TN/FP/FN`, dan grafik perbandingan tersimpan di `./outputs_mangrocoat_deit/`.

### b. Skenario Non-Pretrained / From-Scratch (`MangroCoAt_DeiT_Mangrove_Classification_non_pretrained.ipynb`)
1. Buka `MangroCoAt_DeiT_Mangrove_Classification_non_pretrained.ipynb` di Google Colab dengan runtime **GPU L4** (sangat disarankan karena pelatihan dari nol memakan waktu sekitar 2,3 jam pada L4).
2. Klik **Runtime → Run all** dan izinkan *Mount Google Drive*.
3. Notebook melatih ulang seluruh arsitektur `MangroCoAt-DeiT` tanpa bobot *ImageNet* (`pretrained=False`) dengan konfigurasi khusus *from-scratch* (3-Fold Kematangan 60 epoch, 1-Fold Buah & Daun 55 epoch, *warmup* 8 epoch, LR `3e-4` / `5e-4`, *weight decay* `0,05`, augmentasi geometrik ringan `USE_SCRATCH_AUG=True`) serta **Benchmark Base CoAtNet & Base DeiT3 Non-Pretrained (35 epoch)**.
4. **Output:** Seluruh hasil evaluasi dan grafik tersimpan di `./outputs_mangrocoat_deit_non_pretrained/`.
