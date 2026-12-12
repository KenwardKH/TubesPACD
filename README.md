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

- **Dosen Pengampu:** Prof. Dr. Romi Fadillah Rahmat B.Comp.Sc., M.Sc.
- **Program Studi:** Teknologi Informasi, Fasilkom-TI, Universitas Sumatera Utara
- **Dataset Resmi:** [Google Drive Dataset Mangrove PACD 2026](https://drive.google.com/drive/folders/1hj-LL7Sx8WCs5q7kzQ32BQR8bnUk_kMQ?usp=sharing)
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

## Ringkasan Hasil Evaluasi (Data Uji Bersih, 0% Data Leak)

| Percobaan & Model | Kematangan Buah | Spesies Buah | Jenis Daun | Rata-rata Akurasi | Mean Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ZoomMaxViT** (`USE_SSR=True`) | 93,69% (n=301) | 100,00% (n=272) | 100,00% (n=125) | **97,90%** | 0,9789 |
| **ZoomMaxViT** (`USE_SSR=False` / Ablasi) | 96,01% (n=301) | 100,00% (n=272) | 100,00% (n=125) | **98,67%** | 0,9867 |
| **MViTv2-Small + ECA** (`pretrained_eca`) | 96,97% (n=198) | 99,61% (n=256) | 100,00% (n=124) | **98,86%** | 0,9879 |
| **MangroCoAt-DeiT** (*Non-Pretrained*) | 96,68% (n=301) | 100,00% (n=272) | 100,00% (n=124) | **98,89%** | 0,9889 |
| **MangroCoAt-DeiT** (*Pretrained* — Utama) | **99,34%** (n=301) | **100,00%** (n=272) | **100,00%** (n=124) | **99,78%** | **0,9978** |

---

## Ringkasan Audit Dataset, Pembagian Data, & Pra-Pemrosesan

Seluruh notebook menerapkan pemeriksaan *hash* MD5 untuk menghapus duplikat internal serta mencegah kebocoran data (*data leakage*) antara *Training*, *Validation*, dan *Testing* (`Train ∩ Test = 0`), serta mengisolasi 4.125 file pada folder `augmented/` daun agar evaluasi daun murni pada 825 citra asli.

| Tugas | Data Awal (Latih / Uji) | Data Bersih Final (Train / Val / Test) | Pra-Pemrosesan & Kebijakan Augmentasi |
| :--- | :--- | :--- | :--- |
| **Kematangan Buah** | 1.163 / 320 *(Percobaan 2: 830 / 480 incl. kelas 3)* | • **Exp 1:** 705 / 118 / 301<br>• **Exp 2:** 555 / 99 / 198 *(352 dgn kelas 3)*<br>• **Exp 3:** 823 (5-Fold, ~658/165) / 301 | • **Exp 1:** SSR 35% (diuji ablasi tanpa SSR) + 2-Pass RoI-Zoom (+20% margin), 0% augmentasi<br>• **Exp 2:** Letterbox 224×224 + Color Aug (brightness/contrast/saturation)<br>• **Exp 3:** Color-Pure Letterbox 384×384 (Stream A) + RoI Crop margin 12% (Stream B) + 30 fitur LZ-CGD; 0% augmentasi pada Pretrained, augmentasi geometrik ringan pada Non-Pretrained |
| **Spesies Buah** | 1.088 / 272 *(Percobaan 2: 674 / 272)* | • **Exp 1:** 905 / 151 / 272<br>• **Exp 2:** 570 / 101 / 256<br>• **Exp 3:** 1.056 (1-Fold, ~845/211) / 272 | • **Exp 1 & 3:** *Propagule Fold* (memangkas tepi hitam, membelah pangkal–ujung, menumpuk vertikal sehingga detail ~4,3× lebih besar)<br>• **Exp 2:** Letterbox 224×224 + Color Aug & H-Flip |
| **Jenis Daun** | 825 asli (+4.125 `augmented/` diisolasi) | • **Exp 1:** 577 / 123 / 125<br>• **Exp 2:** 577 / 124 / 124<br>• **Exp 3:** 701 (1-Fold, ~561/140) / 124 | • **Exp 1 & 3:** *Lab-Otsu Tight-Crop* (margin 5%; *Adaptive Edge-Color* pada Exp 3) sehingga detail urat daun ~7,5× lebih jelas<br>• **Exp 2:** Letterbox 224×224 + Color Aug & H-Flip |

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
