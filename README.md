# ShowImage

**ShowImage** adalah aplikasi desktop berbasis Python untuk pengolahan citra digital (*Digital Image Processing*). Aplikasi ini menyediakan berbagai fitur untuk memproses, menganalisis, menampilkan, dan menyimpan gambar melalui antarmuka grafis.

## Fitur

### 1. Image Processing
- Mean Filter
- Grayscale image processing
- Morphological operations:
  - Dilation
  - Erosion
  - Opening
  - Closing
  - Skeletonizing

### 2. Image Thresholding
- Global Thresholding:
  - Binary
  - Binary Inverse
  - Truncate
  - To Zero
  - To Zero Inverse
- Adaptive Thresholding:
  - Adaptive Mean
  - Adaptive Gaussian
- Otsu Thresholding

### 3. Shape Detection
- Identifikasi bentuk berdasarkan kontur objek.

### 4. Color Processing
- Color Tracking:
  - Blue
  - Green
  - Red
  - Yellow
- HSV Color Picker

### 5. Object Detection
- Deteksi objek menggunakan Haar Cascade Classifier.
- Menggunakan file classifier `cars.xml`.

### 6. Image Saving
- Menyimpan hasil pemrosesan gambar dalam format PNG dan JPEG.

## Teknologi

Project ini dikembangkan menggunakan:

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| PySide6 | Antarmuka grafis |
| OpenCV | Pengolahan citra dan deteksi objek |
| NumPy | Operasi array dan citra |
| Pillow | Pemrosesan gambar |
| Matplotlib | Visualisasi gambar dan grafik |

## Struktur Project

```text
01_ShowImage/
│
├── main.py          # Program utama aplikasi
├── function.py      # Fungsi pengolahan citra
├── labeln.ui        # Desain antarmuka aplikasi
├── cars.xml         # Haar Cascade classifier
├── .gitignore       # Konfigurasi Git
└── README.md        # Dokumentasi project
```

## Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/Mattmayoo/01_ShowImage.git
```

### 2. Masuk ke Folder Project

```bash
cd 01_ShowImage
```

### 3. Buat Virtual Environment

```bash
python -m venv .venv
```

### 4. Aktifkan Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Instal Dependensi

```bash
python -m pip install --upgrade pip
pip install PySide6 opencv-python numpy Pillow matplotlib
```

## Menjalankan Aplikasi

Pastikan seluruh file utama berada dalam satu folder, kemudian jalankan:

```bash
python main.py
```

## Catatan

- File `labeln.ui` diperlukan untuk memuat antarmuka aplikasi.
- File `cars.xml` merupakan classifier Haar Cascade yang disertakan dalam project.
- Aplikasi dapat menggunakan file sementara `temp_rgb.png` selama proses pengolahan gambar.

## Repository

GitHub: https://github.com/Mattmayoo/01_ShowImage

---

**ShowImage — Digital Image Processing Application**
