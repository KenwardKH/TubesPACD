# Klasifikasi Citra Mangrove (PACD 2026)

Panduan ini berisi cara menjalankan seluruh eksperimen pada proyek klasifikasi tingkat kematangan buah, spesies buah, dan jenis daun mangrove menggunakan Google Colab.

## Daftar Notebook Eksperimen

| Eksperimen | File Notebook | Arsitektur | Resolusi | GPU yang Didukung |
| :--- | :--- | :--- | :---: | :--- |
| **Eksperimen 1** | `ZoomMaxViT_Mangrove_Classification_cleaned.ipynb` | MaxViT-Tiny + SimAM + GeM + 2-Pass RoI-Zoom | 224×224 | Google Colab **T4** / L4 (FP16 AMP) |
| **Eksperimen 2** | `MViTv2-Large_ECA.ipynb` | MViTv2-Large + ECA (*Multi-Task Learning*) | 224×224 | Google Colab **T4** / L4 (FP16 AMP) |
| **Eksperimen 3 (Utama)** | `MangroCoAt_DeiT_Mangrove_Classification.ipynb` | CoAtNet-RMLP-2-384 + DeiT3-Base-384 + FiLM (30 fitur LZ-CGD) | 384×384 | Google Colab **L4** (BF16) atau **T4** (FP16 otomatis) |

---

## Prasyarat Umum (Google Colab)

1. Gunakan akun Google dengan akses **Google Drive** untuk menyimpan dataset.
2. Buka notebook di **Google Colab**, lalu pilih menu **Runtime → Change runtime type → Hardware accelerator: GPU (T4 atau L4)**.
3. Koneksi internet aktif di sesi Colab diperlukan pada sel awal untuk mengunduh pustaka (`timm`, `opencv-python-headless`, `scikit-learn`, `seaborn`, dll.) dan bobot *pretrained* dari HuggingFace/TIMM.

---

## 1. Cara Menjalankan Eksperimen 1 (`ZoomMaxViT_Mangrove_Classification_cleaned.ipynb`)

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
1. Buka `ZoomMaxViT_Mangrove_Classification_cleaned.ipynb` di Google Colab dengan runtime **GPU (T4/L4)**.
2. Klik **Runtime → Run all** (atau jalankan sel dari atas ke bawah secara berurutan).
3. Saat muncul permintaan izin *Mount Google Drive*, klik **Connect to Google Drive** dan berikan akses.
4. Notebook akan otomatis melakukan:
   - Instalasi pustaka (`timm>=1.0.0`, `opencv-python-headless`, `scikit-learn`, `seaborn`, `pandas`, `openpyxl`).
   - Audit duplikasi MD5 dan pembersihan anomali `.xml` (*0% data leak*).
   - Pelatihan 3 model terpisah (Kematangan Buah, Spesies Buah, Jenis Daun) serta evaluasi pada *test set*.
5. **Output:** Kurva pelatihan, *confusion matrix*, visualisasi *bounding box*, dan tabel rekapitulasi disimpan di folder `./outputs_zoommaxvit/`.

---

## 2. Cara Menjalankan Eksperimen 2 (`MViTv2-Large_ECA.ipynb`)

### a. Struktur Folder Dataset
Letakkan dataset di Google Drive pada path **`My Drive/Colab Notebooks/Tugas Besar PACD/`** (sesuai `BASE_DIR` di dalam sel notebook):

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
- Dataset spesies propagul dibaca berdasarkan nama kelas `Mucronata` dan `Stylosa` pada nama folder atau file.
- Anotasi *bounding box* kematangan propagul menggunakan file `.xml` berformat Pascal VOC dengan nama file yang sama seperti gambar.
- Untuk dataset daun, notebook hanya membaca gambar langsung di dalam folder kelas (subfolder `augmented/` tidak dipakai).
- Kelas `3 Mendekati Matang` pada dataset kematangan hanya digunakan untuk inferensi *bounding box*, bukan untuk pelatihan atau evaluasi klasifikasi.

### b. Langkah Menjalankan
1. Susun folder dataset di Google Drive sesuai path `/content/drive/MyDrive/Colab Notebooks/Tugas Besar PACD/` (atau ubah variabel `BASE_DIR` pada sel pertama jika folder disimpan di lokasi lain).
2. Buka `MViTv2-Large_ECA.ipynb` di Google Colab dengan runtime **GPU (T4/L4)**.
3. Jalankan sel utama (**Runtime → Run all**). Notebook terdiri dari satu alur *pipeline* yang otomatis memasang dependensi (`timm==1.0.15`, `scikit-learn`, `seaborn`, `lxml`), melakukan *mount* Google Drive, memproses data, melatih model *Multi-Task MViTv2-Large + ECA* selama 15 *epoch*, dan menampilkan metrik evaluasi serta *confusion matrix*.
4. **Output:** Hasil pelatihan, grafik, dan prediksi disimpan di direktori `/content/`.

---

## 3. Cara Menjalankan Eksperimen 3 (`MangroCoAt_DeiT_Mangrove_Classification.ipynb`)

### a. Struktur Folder Dataset
Menggunakan struktur folder dataset asli yang sama persis dengan **Eksperimen 1** di atas (`/content/drive/MyDrive/PACD/Tubes/Dataset` atau `/content/drive/MyDrive/Dataset`).

### b. Langkah Menjalankan
1. Buka `MangroCoAt_DeiT_Mangrove_Classification.ipynb` di Google Colab dengan runtime **GPU (L4 atau T4)**.
   - Pada **GPU L4**, notebook otomatis berjalan dengan presisi **Native BF16**.
   - Pada **GPU T4**, notebook otomatis menyesuaikan ke presisi **FP16 AMP** agar tetap berjalan lancar.
2. Klik **Runtime → Run all** dan izinkan akses *Mount Google Drive* saat diminta.
3. Notebook akan otomatis menjalankan:
   - Instalasi pustaka (`timm>=1.0.0`, `opencv-python-headless`, `scikit-learn`, `scipy`, `seaborn`, `pandas`, `openpyxl`).
   - Audit MD5 menyeluruh (menghapus duplikat internal dan irisan *Train-Test* dari sisi *Training* agar data uji 100% *unseen*).
   - Ekstraksi 30 fitur botani klasik (**LZ-CGD**) dan pelatihan *Dual-Backbone* (**CoAtNet-RMLP-2-384** dan **DeiT3-Base-384**), termasuk *5-Fold Cross-Validation* untuk tugas Kematangan Buah.
   - Kalibrasi *Out-of-Fold* (*Temperature Scaling* dan bobot *ensemble*) serta evaluasi akhir pada data uji resmi.
4. **Output:** Kurva pelatihan, *confusion matrix*, tabel `TP/TN/FP/FN`, dan ringkasan *leaderboard* disimpan di folder `./outputs_mangrocoat_deit/`.

