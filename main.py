import sys
import numpy as np
import cv2
import function
from PIL import Image

from PySide6.QtWidgets import (
    QApplication, QFileDialog, QMessageBox, QDialog,
    QVBoxLayout, QInputDialog, QLabel, QScrollArea,
    QPushButton, QHBoxLayout, QComboBox, QSlider,
    QFormLayout, QMenu
)
from PySide6.QtGui import QPixmap, QImage, QAction
from PySide6.QtCore import QFile, Qt, QTimer
from PySide6.QtUiTools import QUiLoader

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class ShowImage:

    def __init__(self):
        self.loader = QUiLoader()
        self.ui_file = QFile('labeln.ui')
        self.ui_file.open(QFile.ReadOnly)
        self.window = self.loader.load(self.ui_file)
        self.ui_file.close()

        if self.window is None:
            raise RuntimeError('Gagal membuka file labeln.ui')

        self.rgb_image = None
        self.original_rgb_image = None
        self.gray_image_data = None
        self.rotation_source_image = None

        self.histogram_dialog = None
        self.rgb_histogram_dialog = None
        self.equal_histogram_dialog = None

        # Dialog hasil deteksi tepi
        self.sobel_dialog = None
        self.canny_dialog = None
        self.prewitt_dialog = None
        self.roberts_dialog = None

        # Dialog hasil morfologi
        self.morphology_dialogs = []

        # Dialog hasil Global Thresholding (H1)
        self.threshold_dialogs = []

        # Dialog hasil Adaptive Thresholding (H2)
        self.adaptive_threshold_dialogs = []

        # Dialog hasil Otsu Thresholding (H2)
        self.otsu_threshold_dialogs = []

        # Dialog hasil Adaptive dan Otsu Thresholding (H2)
        self.adaptive_threshold_dialogs = []
        self.otsu_threshold_dialogs = []

        self.window.loadButton.clicked.connect(self.load_image)
        self.window.saveButton.clicked.connect(self.save_image)

        self.window.actionOpen.triggered.connect(self.load_image)
        self.window.actionSave.triggered.connect(self.save_image)

        self.window.actionGrayscale1.triggered.connect(self.gray_image1)
        self.window.actionGrayscale2.triggered.connect(self.gray_image2)

        self.window.brightnessSlider.setMinimum(-255)
        self.window.brightnessSlider.setMaximum(255)
        self.window.brightnessSlider.setValue(0)
        self.window.brightnessSlider.hide()
        self.window.brightnessSlider.valueChanged.connect(self.brightness_image)
        self.window.actionBrightness.triggered.connect(self.show_brightness_controls)

        self.window.contrastSlider.setMinimum(0)
        self.window.contrastSlider.setMaximum(30)
        self.window.contrastSlider.setValue(16)
        self.window.contrastSlider.hide()
        self.window.contrastSlider.valueChanged.connect(self.simple_contrast)
        self.window.actionSimple_Contrast.triggered.connect(self.show_contrast_controls)

        self.window.actionContrast_Stretching.triggered.connect(self.contrast_stretching)
        self.window.actionNegative_Image.triggered.connect(self.negative_image)
        self.window.actionBinary_Image.triggered.connect(self.binary_image)

        self.window.actionGray_Histogram.triggered.connect(self.gray_histogram)
        self.window.actionRGB_Histogram.triggered.connect(self.rgb_histogram)
        self.window.actionEqual_Histogram.triggered.connect(self.equal_histogram)

        self.window.actionTranslation.triggered.connect(
            self.translation_image
        )

        self.window.actionRotate_0.triggered.connect(
            lambda: self.rotation_image(0)
        )

        self.window.actionRotate_45.triggered.connect(
            lambda: self.rotation_image(45)
        )

        self.window.actionRotate_90.triggered.connect(
            lambda: self.rotation_image(90)
        )

        self.window.actionRotate_180.triggered.connect(
            lambda: self.rotation_image(180)
        )

        self.window.actionRotate_Negative_45.triggered.connect(
            lambda: self.rotation_image(-45)
        )

        self.window.actionRotate_Negative_90.triggered.connect(
            lambda: self.rotation_image(-90)
        )

        self.window.actionSkewedImage.triggered.connect(
            self.skewed_image
        )

        self.window.actionZoomIn.triggered.connect(
            self.zoom_in_image
        )

        self.window.actionZoomOut.triggered.connect(
            self.zoom_out_image
        )

        # B4 - CROP IMAGE
        self.window.actionCropImage.triggered.connect(
            self.crop_image_clicked
        )

        self.window.txInput.setMinimum(-1000)
        self.window.txInput.setMaximum(1000)
        self.window.txInput.setValue(0)

        self.window.tyInput.setMinimum(-1000)
        self.window.tyInput.setMaximum(1000)
        self.window.tyInput.setValue(0)

        self.window.actionRotate_0.triggered.connect(
            lambda checked=False: self.rotate_image(0)
        )
        self.window.actionRotate_Negative_45.triggered.connect(
            lambda checked=False: self.rotate_image(-45)
        )
        self.window.actionRotate_45.triggered.connect(
            lambda checked=False: self.rotate_image(45)
        )
        self.window.actionRotate_Negative_90.triggered.connect(
            lambda checked=False: self.rotate_image(-90)
        )
        self.window.actionRotate_90.triggered.connect(
            lambda checked=False: self.rotate_image(90)
        )
        self.window.actionRotate_180.triggered.connect(
            lambda checked=False: self.rotate_image(180)
        )

        self.window.actionTranspose.triggered.connect(self.transpose_image)

        # MENU RESIZE (B3)
        self.window.actionZoomIn.triggered.connect(self.zoom_in_image)
        self.window.actionZoomOut.triggered.connect(self.zoom_out_image)
        self.window.actionSkewedImage.triggered.connect(self.skewed_image)

        # MENU ARITHMETIC OPERATIONS (C1)
        self.window.actionMultiplication.triggered.connect(
            self.multiplication_image
        )
        self.window.actionDivision.triggered.connect(
            self.division_image
        )
        self.window.actionAddition.triggered.connect(
            self.addition_image
        )
        self.window.actionSubtraction.triggered.connect(
            self.subtraction_image
        )

        # MENU BOOLEAN OPERATIONS (C2)
        self.window.actionAND.triggered.connect(self.and_image)
        self.window.actionOR.triggered.connect(self.or_image)
        self.window.actionXOR.triggered.connect(self.xor_image)

        # MENU FILTERING (D1 - KONVOLUSI 2D)
        self.window.actionFilte1.triggered.connect(self.filtering_image)

        # MENU IMAGE SMOOTHING (D2 - MEAN FILTER)
        self.window.actionMeanFilter.triggered.connect(
            self.mean_filter_image
        )

        # MENU IMAGE SMOOTHING (D3 - GAUSSIAN FILTER)
        self.window.actionGaussianFilter.triggered.connect(
            self.gaussian_filter_image
        )

        # MENU IMAGE SHARPENING (D4)
        self.window.actionSharpeningImage.triggered.connect(
            self.sharpening_image
        )

        # MENU NONLINEAR FILTERING (D5 - MEDIAN FILTER)
        self.window.actionMedianFilter.triggered.connect(
            self.median_filter_image
        )

        # MENU NONLINEAR FILTERING (D6 - MAX FILTER)
        self.window.actionMaxFilter.triggered.connect(
            self.max_filter_image
        )

        # MENU EDGE DETECTION (F1 - SOBEL)
        self.window.actionSobel.triggered.connect(
            self.sobel_clicked
        )

        # MENU EDGE DETECTION (F2 - CANNY)
        self.window.actionCanny.triggered.connect(
            self.canny_clicked
        )

        # MENU EDGE DETECTION (F3 - PREWITT)
        self.window.actionPrewitt.triggered.connect(
            self.prewitt_clicked
        )

        # MENU EDGE DETECTION (F4 - ROBERTS)
        self.window.actionRoberts.triggered.connect(
            self.roberts_clicked
        )

        # ==================================
        # MENU MORFOLOGI CITRA (G1)
        # ==================================

        self.window.actionDilasi.triggered.connect(
            self.dilasi_clicked
        )

        self.window.actionErosi.triggered.connect(
            self.erosi_clicked
        )

        self.window.actionOpening.triggered.connect(
            self.opening_clicked
        )

        self.window.actionClosing.triggered.connect(
            self.closing_clicked
        )

        # G1 - SKELETONIZING
        self.window.actionSkeletonizing.triggered.connect(
            self.skeletonizing_clicked
        )

        # Menyimpan referensi popup agar tetap aktif.
        self.resize_dialogs = []

        # Dialog hasil Crop Image (B4)
        self.crop_dialogs = []

        # ==================================
        # MENU GLOBAL THRESHOLDING (H1)
        # ==================================

        self.menu_h1 = self.window.menuLocal_Thresholding.addMenu(
            'H1 - Global Thresholding'
        )

        # Binary
        self.actionThresholdBinary = QAction(
            'Binary', self.window
        )

        # Binary Invers
        self.actionThresholdBinaryInv = QAction(
            'Binary Invers', self.window
        )

        # Trunc
        self.actionThresholdTrunc = QAction(
            'Trunc', self.window
        )

        # To Zero
        self.actionThresholdToZero = QAction(
            'To Zero', self.window
        )

        # To Zero Invers
        self.actionThresholdToZeroInv = QAction(
            'To Zero Invers', self.window
        )

        # Menambahkan QAction ke menu H1
        self.menu_h1.addAction(self.actionThresholdBinary)
        self.menu_h1.addAction(self.actionThresholdBinaryInv)
        self.menu_h1.addAction(self.actionThresholdTrunc)
        self.menu_h1.addAction(self.actionThresholdToZero)
        self.menu_h1.addAction(self.actionThresholdToZeroInv)

        # Menghubungkan QAction ke handler
        self.actionThresholdBinary.triggered.connect(
            self.threshold_binary_clicked
        )

        self.actionThresholdBinaryInv.triggered.connect(
            self.threshold_binary_inv_clicked
        )

        self.actionThresholdTrunc.triggered.connect(
            self.threshold_trunc_clicked
        )

        self.actionThresholdToZero.triggered.connect(
            self.threshold_tozero_clicked
        )

        self.actionThresholdToZeroInv.triggered.connect(
            self.threshold_tozero_inv_clicked
        )

        # ==================================
        # MENU ADAPTIVE THRESHOLDING (H2)
        # ==================================

        self.menu_h2 = self.window.menuLocal_Thresholding.addMenu(
            'H2 - Adaptive Thresholding'
        )

        # Mean Thresholding
        self.actionAdaptiveMean = QAction(
            'Mean Thresholding', self.window
        )

        # Gaussian Thresholding
        self.actionAdaptiveGaussian = QAction(
            'Gaussian Thresholding', self.window
        )

        # Tambahkan QAction ke menu H2
        self.menu_h2.addAction(self.actionAdaptiveMean)
        self.menu_h2.addAction(self.actionAdaptiveGaussian)

        # Hubungkan QAction ke handler
        self.actionAdaptiveMean.triggered.connect(
            self.mean_thresholding_clicked
        )

        self.actionAdaptiveGaussian.triggered.connect(
            self.gaussian_thresholding_clicked
        )

        # Menu Otsu Thresholding
        self.actionOtsuThresholding = QAction(
            'Otsu Thresholding', self.window
        )
        self.menu_h2.addAction(self.actionOtsuThresholding)

        self.actionOtsuThresholding.triggered.connect(
            self.otsu_thresholding_clicked
        )


        # ==================================
        # MENU IDENTIFIKASI BENTUK (H3)
        # ==================================

        self.menu_h3 = self.window.menuLocal_Thresholding.addMenu(
            'H3 - Identifikasi Bentuk'
        )

        self.actionIdentifyShapes = QAction(
            'Identifikasi Bentuk (Contour)', self.window
        )

        self.menu_h3.addAction(self.actionIdentifyShapes)

        self.actionIdentifyShapes.triggered.connect(
            self.identify_shapes_clicked
        )

        # ==================================
        # I1 - MENU COLOR TRACKING
        # ==================================

        self.actionColorTracking = QAction('Color Tracking', self.window)

        self.window.menuColorOperation.addAction(self.actionColorTracking)

        self.actionColorTracking.triggered.connect(
            self.color_tracking_clicked
        )

        # ==================================
        # I2 - COLOR PICKER
        # ==================================

        self.actionColorPicker = QAction(
            'Color Picker',
            self.window
        )

        self.window.menuColorOperation.addAction(
            self.actionColorPicker
        )

        self.actionColorPicker.triggered.connect(
            self.color_picker_clicked
        )

        # Object Detection - Haar Cascade
        self.action_haar_cascade = QAction(
            "Object Detection - Haar Cascade",
            self.window
        )

        self.window.menuColorOperation.addAction(
            self.action_haar_cascade
        )

        self.action_haar_cascade.triggered.connect(
            self.object_detection_clicked
        )

        # ==================================
        # I1 - INISIALISASI ATRIBUT
        # ==================================

        self.color_tracking_cap = None
        self.color_tracking_timer = None
        self.color_tracking_dialog = None

        self.color_tracking_labels = []
        self.color_tracking_combo = None
        self.color_tracking_status = None
        self.color_tracking_count_label = None

        self.button_start_tracking = None
        self.button_stop_tracking = None

        # ==================================
        # I2 - ATRIBUT COLOR PICKER
        # ==================================

        self.color_picker_cap = None
        self.color_picker_timer = None
        self.color_picker_dialog = None

        self.color_picker_labels = []

        self.color_picker_sliders = {}
        self.color_picker_value_labels = {}

        self.button_start_picker = None
        self.button_stop_picker = None

        # Object Detection - Haar Cascade
        self.object_detection_cap = None
        self.object_detection_timer = None
        self.object_detection_dialog = None

        self.object_detection_video_path = None
        self.object_detection_cascade = None

        self.object_detection_video_label = None
        self.object_detection_status_label = None
        self.object_detection_count_label = None

        self.object_detection_button_start = None
        self.object_detection_button_stop = None

        # ==================================
        # MENU ADAPTIVE THRESHOLDING (H2)
        # ==================================

        self.window.actionMeanThresholding.triggered.connect(
            self.mean_thresholding_clicked
        )

        self.window.actionGaussianThresholding.triggered.connect(
            self.gaussian_thresholding_clicked
        )

        self.window.show()

    # ==================================
    # BRIGHTNESS DAN CONTRAST
    # ==================================

    def show_brightness_controls(self, checked=False):
        self.window.brightnessSlider.show()
        self.window.contrastSlider.hide()
        self.apply_current_brightness()

    def show_contrast_controls(self, checked=False):
        self.window.contrastSlider.show()
        self.window.brightnessSlider.hide()
        self.simple_contrast()

    # ==================================
    # LOAD DAN DISPLAY IMAGE
    # ==================================

    def load_image(self, checked=False):
        filename, _ = QFileDialog.getOpenFileName(
            self.window,
            'Pilih Gambar',
            '',
            'Image Files (*.png *.jpg *.jpeg *.bmp)'
        )

        if filename:
            self.original_rgb_image = Image.open(filename).convert('RGB')
            self.rgb_image = self.original_rgb_image.copy()
            self.gray_image_data = None
            self.rotation_source_image = None

            self.window.label2.clear()
            self.display_rgb()

    def display_rgb(self):
        if self.rgb_image is None:
            return

        self.rgb_image.save('temp_rgb.png')
        pixmap = QPixmap('temp_rgb.png')

        self.window.label1.setPixmap(
            pixmap.scaled(
                self.window.label1.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    # ==================================
    # A2 - GRAYSCALE 1
    # ==================================

    def gray_image1(self, checked=False):
        if self.original_rgb_image is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image terlebih dahulu.'
            )
            return

        rgb = np.array(self.original_rgb_image, dtype=np.float64)

        R = rgb[:, :, 0]
        G = rgb[:, :, 1]
        B = rgb[:, :, 2]

        gray = 0.333 * R + 0.333 * G + 0.333 * B

        print('Matriks Piksel Grayscale 1:')
        print(gray)

        gray = np.clip(gray, 0, 255).astype(np.uint8)

        self.update_gray_image(Image.fromarray(gray))
        self.display_gray()

    # ==================================
    # A3 - GRAYSCALE 2
    # ==================================

    def gray_image2(self, checked=False):
        if self.original_rgb_image is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image terlebih dahulu.'
            )
            return

        rgb = np.array(self.original_rgb_image, dtype=np.float64)

        R = rgb[:, :, 0]
        G = rgb[:, :, 1]
        B = rgb[:, :, 2]

        gray = 0.299 * R + 0.587 * G + 0.114 * B

        print('Matriks Piksel Grayscale 2:')
        print(gray)

        gray = np.clip(gray, 0, 255).astype(np.uint8)

        self.update_gray_image(Image.fromarray(gray))
        self.display_gray()

    def display_gray(self):
        if self.gray_image_data is None:
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        qimage = QImage(
            image.data,
            width,
            height,
            width,
            QImage.Format.Format_Grayscale8
        ).copy()

        pixmap = QPixmap.fromImage(qimage)

        scaled_pixmap = pixmap.scaled(
            self.window.label2.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.window.label2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.window.label2.setPixmap(scaled_pixmap)

    def update_gray_image(self, image, update_rotation_source=True):
        if isinstance(image, Image.Image):
            result = image.convert('L').copy()
        else:
            result = Image.fromarray(
                np.asarray(image, dtype=np.uint8)
            ).convert('L')

        self.gray_image_data = result

        if update_rotation_source:
            self.rotation_source_image = result.copy()

    # ==================================
    # A4 - BRIGHTNESS
    # ==================================

    def brightness_image(self, brightness):
        if self.original_rgb_image is None:
            return

        rgb = np.array(self.original_rgb_image, dtype=np.float64)

        R = rgb[:, :, 0]
        G = rgb[:, :, 1]
        B = rgb[:, :, 2]

        gray = 0.299 * R + 0.587 * G + 0.114 * B

        result = gray + brightness
        result = np.clip(result, 0, 255).astype(np.uint8)

        self.update_gray_image(Image.fromarray(result))
        self.display_gray()

    def apply_current_brightness(self, checked=False):
        brightness = self.window.brightnessSlider.value()
        self.brightness_image(brightness)

    # ==================================
    # A5 - SIMPLE CONTRAST
    # ==================================

    def simple_contrast(self, value=None):
        if self.original_rgb_image is None:
            return

        rgb = np.array(self.original_rgb_image, dtype=np.float64)

        R = rgb[:, :, 0]
        G = rgb[:, :, 1]
        B = rgb[:, :, 2]

        gray = 0.299 * R + 0.587 * G + 0.114 * B
        c = (30 - self.window.contrastSlider.value()) / 10

        result = gray * c
        result = np.clip(result, 0, 255).astype(np.uint8)

        print('Nilai Kontras:', c)
        print('Matriks Piksel Simple Contrast:')
        print(result)

        self.update_gray_image(Image.fromarray(result))
        self.display_gray()

    # ==================================
    # A6 - CONTRAST STRETCHING
    # ==================================

    def contrast_stretching(self, checked=False):
        if self.original_rgb_image is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image terlebih dahulu.'
            )
            return

        rgb = np.array(self.original_rgb_image, dtype=np.float64)

        red = rgb[:, :, 0]
        green = rgb[:, :, 1]
        blue = rgb[:, :, 2]

        gray = 0.299 * red + 0.587 * green + 0.114 * blue

        Tmin = 0
        Tmax = 255

        height, width = gray.shape

        for i in range(height):
            for j in range(width):
                if gray[i, j] > Tmax:
                    gray[i, j] = Tmin

                if gray[i, j] < Tmin:
                    gray[i, j] = Tmin

        Rmin = np.min(gray)
        Rmax = np.max(gray)

        result = np.zeros((height, width), dtype=np.float64)

        for i in range(height):
            for j in range(width):
                R = gray[i, j]

                if Rmax != Rmin:
                    S = (R - Rmin) / (Rmax - Rmin) * 255
                else:
                    S = R

                result[i, j] = S

        print('Nilai Rmin:', Rmin)
        print('Nilai Rmax:', Rmax)
        print('Matriks Piksel Contrast Stretching:')
        print(result)

        result = np.clip(result, 0, 255).astype(np.uint8)

        self.update_gray_image(Image.fromarray(result))
        self.display_gray()

    # ==================================
    # A7 - NEGATIVE IMAGE
    # ==================================

    def negative_image(self, checked=False):
        if self.original_rgb_image is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image terlebih dahulu.'
            )
            return

        maximum_intensity = 255

        rgb = np.array(self.original_rgb_image, dtype=np.float64)

        R = rgb[:, :, 0]
        G = rgb[:, :, 1]
        B = rgb[:, :, 2]

        gray = 0.299 * R + 0.587 * G + 0.114 * B
        result = maximum_intensity - gray

        result = np.clip(
            result, 0, maximum_intensity
        ).astype(np.uint8)

        print('Konstanta Maximum Intensity:', maximum_intensity)
        print('Matriks Piksel Negative Image:')
        print(result)

        self.update_gray_image(Image.fromarray(result))
        self.display_gray()

    # ==================================
    # A8 - BINARY IMAGE
    # ==================================

    def binary_image(self, checked=False):
        if self.original_rgb_image is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image terlebih dahulu.'
            )
            return

        threshold = 128

        rgb = np.array(self.original_rgb_image, dtype=np.float64)

        R = rgb[:, :, 0]
        G = rgb[:, :, 1]
        B = rgb[:, :, 2]

        gray = 0.299 * R + 0.587 * G + 0.114 * B

        result = np.where(gray >= threshold, 255, 0)
        result = result.astype(np.uint8)

        print('Nilai Threshold:', threshold)
        print('Matriks Piksel Binary Image:')
        print(result)

        self.update_gray_image(Image.fromarray(result))
        self.display_gray()

    # ==================================
    # A9 - GRAYSCALE HISTOGRAM
    # ==================================

    def gray_histogram(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        gray = np.array(self.gray_image_data.convert('L'))

        histogram, bins = np.histogram(
            gray.flatten(),
            bins=256,
            range=(0, 256)
        )

        print('Matriks Histogram Grayscale:')
        print(histogram)

        self.histogram_dialog = QDialog(self.window)
        self.histogram_dialog.setWindowTitle('Histogram Grayscale')
        self.histogram_dialog.resize(800, 500)

        layout = QVBoxLayout(self.histogram_dialog)

        figure = Figure(figsize=(8, 5))
        canvas = FigureCanvas(figure)
        ax = figure.add_subplot(111)

        ax.bar(
            range(256),
            histogram,
            width=1.0,
            color='gray',
            edgecolor='black'
        )

        ax.set_title('Histogram Citra Grayscale')
        ax.set_xlabel('Intensitas Grayscale')
        ax.set_ylabel('Frekuensi Piksel')
        ax.set_xlim(0, 255)
        ax.grid(True, linestyle='--', alpha=0.4)

        figure.tight_layout()
        layout.addWidget(canvas)
        self.histogram_dialog.show()

    # ==================================
    # A10 - RGB HISTOGRAM
    # ==================================

    def rgb_histogram(self, checked=False):
        if self.original_rgb_image is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image terlebih dahulu.'
            )
            return

        rgb = np.array(self.original_rgb_image.convert('RGB'))

        R = rgb[:, :, 0]
        G = rgb[:, :, 1]
        B = rgb[:, :, 2]

        histogram_R, bins_R = np.histogram(
            R.flatten(), bins=256, range=(0, 256)
        )

        histogram_G, bins_G = np.histogram(
            G.flatten(), bins=256, range=(0, 256)
        )

        histogram_B, bins_B = np.histogram(
            B.flatten(), bins=256, range=(0, 256)
        )

        print('Histogram Red:')
        print(histogram_R)
        print('Histogram Green:')
        print(histogram_G)
        print('Histogram Blue:')
        print(histogram_B)

        self.rgb_histogram_dialog = QDialog(self.window)
        self.rgb_histogram_dialog.setWindowTitle('Histogram Citra RGB')
        self.rgb_histogram_dialog.resize(900, 700)

        layout = QVBoxLayout(self.rgb_histogram_dialog)

        figure = Figure(figsize=(9, 7))
        canvas = FigureCanvas(figure)

        ax1 = figure.add_subplot(311)
        ax1.bar(range(256), histogram_R, width=1.0, color='red')
        ax1.set_title('Histogram Red')
        ax1.set_ylabel('Frekuensi')
        ax1.set_xlim(0, 255)
        ax1.grid(True, linestyle='--', alpha=0.4)

        ax2 = figure.add_subplot(312)
        ax2.bar(range(256), histogram_G, width=1.0, color='green')
        ax2.set_title('Histogram Green')
        ax2.set_ylabel('Frekuensi')
        ax2.set_xlim(0, 255)
        ax2.grid(True, linestyle='--', alpha=0.4)

        ax3 = figure.add_subplot(313)
        ax3.bar(range(256), histogram_B, width=1.0, color='blue')
        ax3.set_title('Histogram Blue')
        ax3.set_xlabel('Intensitas Warna (0-255)')
        ax3.set_ylabel('Frekuensi')
        ax3.set_xlim(0, 255)
        ax3.grid(True, linestyle='--', alpha=0.4)

        figure.tight_layout()
        layout.addWidget(canvas)
        self.rgb_histogram_dialog.show()

    # ==================================
    # A11 - HISTOGRAM EQUALIZATION
    # ==================================

    def equal_histogram(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        gray = np.array(self.gray_image_data.convert('L'))

        hist, bins = np.histogram(gray.flatten(), 256, [0, 256])
        cdf = hist.cumsum()
        cdf_normalized = cdf * hist.max() / cdf.max()
        cdf_m = np.ma.masked_equal(cdf, 0)

        if cdf_m.max() != cdf_m.min():
            cdf_m = (
                (cdf_m - cdf_m.min()) * 255 /
                (cdf_m.max() - cdf_m.min())
            )

            cdf_lookup = np.ma.filled(cdf_m, 0).astype('uint8')
            result = cdf_lookup[gray]
        else:
            result = gray.copy()

        print('Histogram Equalization')
        print('Histogram:')
        print(hist)
        print('CDF:')
        print(cdf)
        print('CDF Normalized:')
        print(cdf_normalized)
        print('Matriks Piksel Hasil Equalization:')
        print(result)

        self.update_gray_image(Image.fromarray(result))
        self.display_gray()

        self.equal_histogram_dialog = QDialog(self.window)
        self.equal_histogram_dialog.setWindowTitle('Histogram Equalization')
        self.equal_histogram_dialog.resize(900, 550)

        layout = QVBoxLayout(self.equal_histogram_dialog)

        figure = Figure(figsize=(9, 5))
        canvas = FigureCanvas(figure)
        ax = figure.add_subplot(111)

        ax.plot(cdf_normalized, color='blue')
        ax.hist(result.flatten(), 256, [0, 256], color='red')
        ax.set_xlim(0, 256)
        ax.set_title('Histogram Equalization')
        ax.set_xlabel('Intensitas Grayscale')
        ax.set_ylabel('Frekuensi')
        ax.legend(['cdf', 'histogram'], loc='upper left')

        figure.tight_layout()
        layout.addWidget(canvas)
        self.equal_histogram_dialog.show()

    # ==================================
    # B1 - TRANSLATION
    # ==================================

    def translation_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        tx = self.window.txInput.value()
        ty = self.window.tyInput.value()

        image = self.gray_image_data.convert('L')

        translation_matrix = (
            1, 0, -tx,
            0, 1, -ty
        )

        result = image.transform(
            image.size,
            Image.Transform.AFFINE,
            translation_matrix,
            resample=Image.Resampling.NEAREST,
            fillcolor=0
        )

        print('B1 - Translasi Citra')
        print('Nilai tx:', tx)
        print('Nilai ty:', ty)
        print('Matriks Transformasi:')
        print([[1, 0, tx], [0, 1, ty]])
        print('Ukuran Citra:', image.size)

        self.update_gray_image(result)
        self.display_gray()

    # ==================================
    # B2 - ROTATION
    # ==================================

    def rotate_image(self, angle):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        if self.rotation_source_image is None:
            self.rotation_source_image = self.gray_image_data.convert('L').copy()

        source = np.array(
            self.rotation_source_image.convert('L'),
            dtype=np.uint8
        )

        height, width = source.shape

        if angle == 0:
            result = source.copy()
            rotation_matrix = np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                dtype=np.float64
            )
        else:
            center = (
                (width - 1) / 2.0,
                (height - 1) / 2.0
            )

            rotation_matrix = cv2.getRotationMatrix2D(
                center, angle, 1.0
            )

            result = cv2.warpAffine(
                source,
                rotation_matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

        print('B2 - Rotation Image')
        print('Sudut Rotasi:', angle)
        print('Ukuran Gambar Sumber:', width, 'x', height)
        print('Ukuran Gambar Hasil:', result.shape[1], 'x', result.shape[0])
        print('Matriks Rotasi:')
        print(rotation_matrix)
        print('Matriks Piksel Hasil Rotasi:')
        print(result)

        self.update_gray_image(
            Image.fromarray(result),
            update_rotation_source=False
        )

        self.display_gray()

    # ==================================
    # B2 - HORIZONTAL MIRRORING
    # ==================================

    def transpose_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        result = cv2.flip(image, 1)

        print('B2 - Horizontal Mirroring')
        print('Ukuran Gambar Awal:', image.shape)
        print('Ukuran Gambar Hasil:', result.shape)
        print('Matriks Piksel Hasil Horizontal Mirroring:')
        print(result)

        self.update_gray_image(Image.fromarray(result))
        self.display_gray()

    # ==================================
    # B3 - MENAMPILKAN HASIL RESIZE
    # ==================================

    def show_resize_result(self, result, window_title):
        result = np.ascontiguousarray(result, dtype=np.uint8)
        height, width = result.shape[:2]

        qimage = QImage(
            result.data,
            width,
            height,
            result.strides[0],
            QImage.Format.Format_Grayscale8
        ).copy()

        pixmap = QPixmap.fromImage(qimage)

        dialog = QDialog(self.window)
        dialog.setWindowTitle(window_title)
        dialog.resize(1000, 700)

        layout = QVBoxLayout(dialog)

        dimension_label = QLabel(
            f'Ukuran hasil: {width} x {height} piksel'
        )
        layout.addWidget(dimension_label)

        scroll_area = QScrollArea(dialog)
        scroll_area.setWidgetResizable(False)
        scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        image_label = QLabel()
        image_label.setPixmap(pixmap)
        image_label.setFixedSize(pixmap.size())
        scroll_area.setWidget(image_label)

        layout.addWidget(scroll_area)

        self.resize_dialogs.append(dialog)
        dialog.show()

        print(window_title)
        print(
            'Ukuran hasil (lebar x tinggi):',
            width, 'x', height
        )
        print('Matriks Piksel Hasil:')
        print(result)

    # ==================================
    # B3 - ZOOM IN
    # ==================================

    def zoom_in_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        scale, accepted = QInputDialog.getDouble(
            self.window,
            'Zoom In',
            'Masukkan skala pembesaran (contoh: 2 untuk 2x):',
            2.0, 1.01, 10.0, 2
        )

        if not accepted:
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))

        result = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC
        )

        print('B3 - Zoom In')
        print('Skala pembesaran:', scale, 'x')

        self.show_resize_result(result, 'B3 - Zoom In')

    # ==================================
    # B3 - ZOOM OUT
    # ==================================

    def zoom_out_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        scale, accepted = QInputDialog.getDouble(
            self.window,
            'Zoom Out',
            'Masukkan skala pengecilan (contoh: 0.5 untuk 50%):',
            0.5, 0.01, 0.99, 2
        )

        if not accepted:
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))

        result = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        print('B3 - Zoom Out')
        print('Skala pengecilan:', scale, 'x')

        self.show_resize_result(result, 'B3 - Zoom Out')


    # ==================================
    # B4 - CROP IMAGE
    # ==================================

    def crop_image_clicked(self, checked=False):

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        # Mengambil citra grayscale
        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        # Input koordinat awal baris
        start_row, accepted = QInputDialog.getInt(
            self.window,
            'B4 - Crop Image',
            f'Start Row (0 - {height - 1}):',
            0, 0, height - 1
        )

        if not accepted:
            return

        # Input koordinat akhir baris
        end_row, accepted = QInputDialog.getInt(
            self.window,
            'B4 - Crop Image',
            f'End Row ({start_row + 1} - {height}):',
            height, start_row + 1, height
        )

        if not accepted:
            return

        # Input koordinat awal kolom
        start_col, accepted = QInputDialog.getInt(
            self.window,
            'B4 - Crop Image',
            f'Start Column (0 - {width - 1}):',
            0, 0, width - 1
        )

        if not accepted:
            return

        # Input koordinat akhir kolom
        end_col, accepted = QInputDialog.getInt(
            self.window,
            'B4 - Crop Image',
            f'End Column ({start_col + 1} - {width}):',
            width, start_col + 1, width
        )

        if not accepted:
            return

        # Proses Crop Image
        result = image[
            start_row:end_row,
            start_col:end_col
        ].copy()

        # Ukuran hasil Crop
        crop_height, crop_width = result.shape

        print('B4 - CROP IMAGE')
        print('Ukuran citra awal:', width, 'x', height)
        print('Start Row:', start_row)
        print('End Row:', end_row)
        print('Start Column:', start_col)
        print('End Column:', end_col)
        print('Ukuran hasil Crop:', crop_width, 'x', crop_height)
        print('Matriks Piksel Hasil Crop:')
        print(result)

        # Menampilkan hasil Crop
        dialog = QDialog(self.window)
        dialog.setWindowTitle('B4 - Crop Image')
        dialog.resize(900, 700)

        layout = QVBoxLayout(dialog)

        label = QLabel(
            f'Ukuran hasil Crop: {crop_width} x {crop_height} piksel'
        )
        layout.addWidget(label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            vmin=0,
            vmax=255,
            interpolation='nearest'
        )

        ax.set_title('B4 - Hasil Crop Image')
        ax.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        # Menyimpan referensi dialog
        self.crop_dialogs.append(dialog)

        dialog.show()


    # ==================================
    # B3 - SKEWED IMAGE
    # ==================================

    def skewed_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        resolutions = {
            'VGA (640 x 480)': (640, 480),
            'SVGA (800 x 600)': (800, 600),
            'XGA (1024 x 768)': (1024, 768),
            'HD (1280 x 720)': (1280, 720),
            'WXGA (1366 x 768)': (1366, 768),
            'HD+ (1600 x 900)': (1600, 900),
            'Full HD (1920 x 1080)': (1920, 1080),
            'QHD (2560 x 1440)': (2560, 1440),
            '4K UHD (3840 x 2160)': (3840, 2160),
            'Custom (isi dimensi sendiri)': None
        }

        pilihan, accepted = QInputDialog.getItem(
            self.window,
            'Skewed Image - Pilih Resolusi',
            'Pilih dimensi gambar keluaran:',
            list(resolutions.keys()),
            5,
            False
        )

        if not accepted:
            return

        if resolutions[pilihan] is not None:
            new_width, new_height = resolutions[pilihan]

        else:
            new_width, accepted_width = QInputDialog.getInt(
                self.window,
                'Skewed Image - Custom',
                'Masukkan lebar baru (pixel):',
                width,
                1,
                10000
            )

            if not accepted_width:
                return

            new_height, accepted_height = QInputDialog.getInt(
                self.window,
                'Skewed Image - Custom',
                'Masukkan tinggi baru (pixel):',
                height,
                1,
                10000
            )

            if not accepted_height:
                return

        interpolation = (
            cv2.INTER_AREA
            if new_width < width or new_height < height
            else cv2.INTER_CUBIC
        )

        result = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=interpolation
        )

        print('B3 - Skewed Image')
        print('Resolusi pilihan:', pilihan)
        print('Dimensi sumber:', width, 'x', height)
        print('Dimensi keluaran:', new_width, 'x', new_height)

        self.show_resize_result(
            result,
            'B3 - Skewed Image'
        )

    # ==================================
    # C1 - MEMUAT CITRA KEDUA
    # ==================================

    def load_second_arithmetic_image(self):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image dan lakukan proses Grayscale terlebih dahulu.'
            )
            return None

        filename, _ = QFileDialog.getOpenFileName(
            self.window,
            'Pilih Citra Kedua',
            '',
            'Image Files (*.png *.jpg *.jpeg *.bmp)'
        )

        if not filename:
            return None

        try:
            second_image = Image.open(filename).convert('L')
        except Exception as error:
            QMessageBox.critical(
                self.window,
                'Gagal Membuka Citra',
                f'Citra kedua tidak dapat dibuka.\n{error}'
            )
            return None

        first_array = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )
        second_array = np.array(second_image, dtype=np.uint8)

        height, width = first_array.shape

        if second_array.shape != first_array.shape:
            second_array = cv2.resize(
                second_array,
                (width, height),
                interpolation=cv2.INTER_LINEAR
            )

        return first_array, second_array

    # ==================================
    # C1 - MULTIPLICATION
    # ==================================

    def multiplication_image(self, checked=False):
        images = self.load_second_arithmetic_image()
        if images is None:
            return

        first_image, second_image = images

        result = (
            first_image.astype(np.float32) *
            second_image.astype(np.float32)
        ) / 255.0

        result = np.clip(result, 0, 255).astype(np.uint8)

        print('C1 - Multiplication')
        print('Ukuran citra pertama:', first_image.shape)
        print('Ukuran citra kedua setelah penyesuaian:', second_image.shape)
        print('Matriks Piksel Hasil Multiplication:')
        print(result)

        self.show_resize_result(result, 'C1 - Multiplication')

    # ==================================
    # C1 - DIVISION
    # ==================================

    def division_image(self, checked=False):
        images = self.load_second_arithmetic_image()
        if images is None:
            return

        first_image, second_image = images

        result = np.zeros(first_image.shape, dtype=np.float32)
        nonzero_mask = second_image != 0

        np.divide(
            first_image.astype(np.float32) * 255.0,
            second_image.astype(np.float32),
            out=result,
            where=nonzero_mask
        )

        result = np.clip(result, 0, 255).astype(np.uint8)

        print('C1 - Division')
        print('Ukuran citra pertama:', first_image.shape)
        print('Ukuran citra kedua setelah penyesuaian:', second_image.shape)
        print('Jumlah piksel pembagi nol:', np.count_nonzero(~nonzero_mask))
        print('Matriks Piksel Hasil Division:')
        print(result)

        self.show_resize_result(result, 'C1 - Division')
    # ==================================
    # C1 - ADDITION
    # ==================================

    def addition_image(self, checked=False):

        images = self.load_second_arithmetic_image()

        if images is None:
            return

        first_image, second_image = images

        result = cv2.add(first_image, second_image)

        print('C1 - ADDITION')
        print('Matriks Citra 1:')
        print(first_image)
        print('Matriks Citra 2:')
        print(second_image)
        print('Matriks Hasil Addition:')
        print(result)

        self.show_resize_result(
            result,
            'C1 - Addition'
        )

    # ==================================
    # C1 - SUBTRACTION
    # ==================================

    def subtraction_image(self, checked=False):

        images = self.load_second_arithmetic_image()

        if images is None:
            return

        first_image, second_image = images

        result = cv2.subtract(first_image, second_image)

        print('C1 - SUBTRACTION')
        print('Matriks Citra 1:')
        print(first_image)
        print('Matriks Citra 2:')
        print(second_image)
        print('Matriks Hasil Subtraction:')
        print(result)

        self.show_resize_result(
            result,
            'C1 - Subtraction'
        )

    # ==================================
    # C2 - BOOLEAN OPERATIONS: AND
    # ==================================

    def and_image(self, checked=False):
        images = self.load_second_arithmetic_image()
        if images is None:
            return

        first_image, second_image = images
        result = cv2.bitwise_and(first_image, second_image)

        print('C2 - Boolean AND')
        print('Ukuran citra pertama:', first_image.shape)
        print('Ukuran citra kedua setelah penyesuaian:', second_image.shape)
        print('Matriks Piksel Hasil AND:')
        print(result)

        self.show_resize_result(result, 'C2 - Boolean AND')

    # ==================================
    # C2 - BOOLEAN OPERATIONS: OR
    # ==================================

    def or_image(self, checked=False):
        images = self.load_second_arithmetic_image()
        if images is None:
            return

        first_image, second_image = images
        result = cv2.bitwise_or(first_image, second_image)

        print('C2 - Boolean OR')
        print('Ukuran citra pertama:', first_image.shape)
        print('Ukuran citra kedua setelah penyesuaian:', second_image.shape)
        print('Matriks Piksel Hasil OR:')
        print(result)

        self.show_resize_result(result, 'C2 - Boolean OR')

    # ==================================
    # C2 - BOOLEAN OPERATIONS: XOR
    # ==================================

    def xor_image(self, checked=False):
        images = self.load_second_arithmetic_image()
        if images is None:
            return

        first_image, second_image = images
        result = cv2.bitwise_xor(first_image, second_image)

        print('C2 - Boolean XOR')
        print('Ukuran citra pertama:', first_image.shape)
        print('Ukuran citra kedua setelah penyesuaian:', second_image.shape)
        print('Matriks Piksel Hasil XOR:')
        print(result)

        self.show_resize_result(result, 'C2 - Boolean XOR')

    # ==================================
    # D1 - FILTERING (KONVOLUSI 2D)
    # ==================================

    def filtering_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        kernel_options = {
            'Kernel 1 - Semua elemen 1': np.array(
                [[1, 1, 1],
                 [1, 1, 1],
                 [1, 1, 1]],
                dtype=np.float64
            ),
            'Kernel 2 - Contoh gradien': np.array(
                [[6, 0, -6],
                 [6, 1, -6],
                 [6, 0, -6]],
                dtype=np.float64
            )
        }

        pilihan, accepted = QInputDialog.getItem(
            self.window,
            'Filtering - Konvolusi 2D',
            'Pilih kernel konvolusi:',
            list(kernel_options.keys()),
            0,
            False
        )

        if not accepted:
            return

        kernel = kernel_options[pilihan]
        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape
        kernel_height, kernel_width = kernel.shape

        print('D1 - Filtering / Konvolusi 2D')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)
        print(
            'Ukuran kernel (tinggi x lebar):',
            kernel_height, kernel_width
        )
        print('Kernel yang digunakan:')
        print(kernel)

        result = function.konvolusi(image, kernel)

        self.show_resize_result(
            result,
            'D1 - Filtering / Konvolusi 2D'
        )

    # ==================================
    # D2 - IMAGE SMOOTHING USING MEAN FILTER
    # ==================================

    def mean_filter_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        kernel_options = {
            'Mean Filter 3x3': np.array(
                [[1/9, 1/9, 1/9],
                 [1/9, 1/9, 1/9],
                 [1/9, 1/9, 1/9]],
                dtype=np.float64
            ),

            'Mean Filter 2x2': np.array(
                [[1/4, 1/4],
                 [1/4, 1/4]],
                dtype=np.float64
            )
        }

        pilihan, accepted = QInputDialog.getItem(
            self.window,
            'D2 - Image Smoothing Using Mean Filter',
            'Pilih ukuran kernel Mean Filter:',
            list(kernel_options.keys()),
            0,
            False
        )

        if not accepted:
            return

        kernel = kernel_options[pilihan]

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape
        kernel_height, kernel_width = kernel.shape

        print('D2 - Image Smoothing Using Mean Filter')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)
        print('Kernel yang digunakan:')
        print(kernel)
        print(
            'Ukuran kernel:',
            kernel_height, 'x', kernel_width
        )

        result = function.mean_filter(image, kernel)

        print('Matriks Piksel Hasil Mean Filter:')
        print(result)

        self.show_resize_result(
            result,
            'D2 - Image Smoothing ' + pilihan
        )

    # ==================================
    # D3 - IMAGE SMOOTHING USING GAUSSIAN FILTER
    # ==================================

    def gaussian_filter_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        kernel_size = 3
        sigma = 1.0

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        kernel = function.gaussian_kernel(
            size=kernel_size,
            sigma=sigma
        )

        print('D3 - Image Smoothing Using Gaussian Filter')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)
        print('Ukuran kernel:', kernel_size, 'x', kernel_size)
        print('Nilai Sigma:', sigma)
        print('Kernel Gaussian:')
        print(kernel)
        print('Jumlah seluruh bobot kernel:', np.sum(kernel))

        result = function.gaussian_filter(
            image,
            size=kernel_size,
            sigma=sigma
        )

        print('Matriks Piksel Hasil Gaussian Filter:')
        print(result)

        self.show_resize_result(
            result,
            'D3 - Image Smoothing Using Gaussian Filter'
        )

    # ==================================
    # D4 - IMAGE SHARPENING
    # ==================================

    def sharpening_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        kernel_options = [
            'Kernel (i) - Laplacian 8-neighbor',
            'Kernel (ii) - Sharpening 8-neighbor',
            'Kernel (iii) - Laplacian 4-neighbor',
            'Kernel (iv) - Sharpening diagonal',
            'Kernel (v) - High-pass diagonal',
            'Kernel (vi) - Laplacian 4-neighbor'
        ]

        pilihan, accepted = QInputDialog.getItem(
            self.window,
            'D4 - Image Sharpening',
            'Pilih kernel high-pass filter:',
            kernel_options,
            0,
            False
        )

        if not accepted:
            return

        kernel_index = kernel_options.index(pilihan) + 1

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        kernel = function.sharpening_kernel(kernel_index)

        print('D4 - Image Sharpening')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)
        print('Kernel yang digunakan:')
        print(kernel)
        print('Jumlah seluruh elemen kernel:', np.sum(kernel))

        result = function.sharpening_filter(
            image,
            kernel_index
        )

        print('Matriks Piksel Hasil Sharpening:')
        print(result)

        self.show_resize_result(
            result,
            'D4 - Image Sharpening - Kernel ' + str(kernel_index)
        )

    # ==================================
    # D5 - NONLINEAR FILTERING (MEDIAN FILTER)
    # ==================================

    def median_filter_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        kernel_size = 7

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        print('D5 - Median Filter')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)
        print('Ukuran window:', kernel_size, 'x', kernel_size)
        print('Jumlah piksel tetangga:', kernel_size * kernel_size)
        print('Posisi median (indeks Python):', 24)
        print('Posisi median (urutan):', 25)

        result = function.median_filter(
            image,
            size=kernel_size
        )

        print('Matriks Piksel Hasil Median Filter:')
        print(result)

        self.show_resize_result(
            result,
            'D5 - Median Filter 7x7'
        )

    # ==================================
    # D6 - NONLINEAR FILTERING (MAX FILTER)
    # ==================================

    def max_filter_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        kernel_size = 7

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        print('D6 - Max Filter')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)
        print('Ukuran window:', kernel_size, 'x', kernel_size)
        print('Jumlah piksel tetangga:', kernel_size * kernel_size)

        result = function.max_filter(
            image,
            size=kernel_size
        )

        print('Matriks Piksel Hasil Max Filter:')
        print(result)

        self.show_resize_result(
            result,
            'D6 - Max Filter 7x7'
        )

    # ==================================
    # F1 - EDGE DETECTION (SOBEL)
    # ==================================

    def sobel_clicked(self, checked=False):

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        print('F1 - Edge Detection menggunakan Sobel')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)

        result = function.sobel_filter(image)

        print('Matriks Piksel Hasil Sobel:')
        print(result)

        self.sobel_dialog = QDialog(self.window)
        self.sobel_dialog.setWindowTitle(
            'F1 - Edge Detection menggunakan Sobel'
        )
        self.sobel_dialog.resize(900, 700)

        layout = QVBoxLayout(self.sobel_dialog)

        dimension_label = QLabel(
            f'Ukuran hasil: {width} x {height} piksel'
        )
        layout.addWidget(dimension_label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            interpolation='bicubic'
        )

        ax.set_title('Hasil Deteksi Tepi - Sobel')
        ax.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        self.sobel_dialog.show()

    # ==================================
    # F2 - EDGE DETECTION (CANNY)
    # ==================================

    def canny_clicked(self, checked=False):

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        low_threshold = 50
        high_threshold = 150

        print('F2 - Edge Detection menggunakan Canny')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)
        print('Low Threshold:', low_threshold)
        print('High Threshold:', high_threshold)
        print('Gaussian Kernel: 5x5')
        print('Sigma: 1.4')

        result = function.canny_filter(
            image,
            low_threshold=low_threshold,
            high_threshold=high_threshold
        )

        print('Matriks Piksel Hasil Canny:')
        print(result)

        self.canny_dialog = QDialog(self.window)
        self.canny_dialog.setWindowTitle(
            'F2 - Edge Detection menggunakan Canny'
        )
        self.canny_dialog.resize(900, 700)

        layout = QVBoxLayout(self.canny_dialog)

        dimension_label = QLabel(
            f'Ukuran hasil: {width} x {height} piksel'
        )
        layout.addWidget(dimension_label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            interpolation='bicubic'
        )

        ax.set_title('Hasil Deteksi Tepi - Canny')
        ax.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        self.canny_dialog.show()

    # ==================================
    # F3 - EDGE DETECTION (PREWITT)
    # ==================================

    def prewitt_clicked(self, checked=False):

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        print('F3 - Edge Detection menggunakan Prewitt')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)

        result = function.prewitt_filter(image)

        print('Matriks Piksel Hasil Prewitt:')
        print(result)

        self.prewitt_dialog = QDialog(self.window)
        self.prewitt_dialog.setWindowTitle(
            'F3 - Edge Detection menggunakan Prewitt'
        )
        self.prewitt_dialog.resize(900, 700)

        layout = QVBoxLayout(self.prewitt_dialog)

        dimension_label = QLabel(
            f'Ukuran hasil: {width} x {height} piksel'
        )
        layout.addWidget(dimension_label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            interpolation='bicubic'
        )

        ax.set_title('Hasil Deteksi Tepi - Prewitt')
        ax.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        self.prewitt_dialog.show()

    # ==================================
    # F4 - EDGE DETECTION (ROBERTS)
    # ==================================

    def roberts_clicked(self, checked=False):

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        print('F4 - Edge Detection menggunakan Roberts')
        print('Ukuran citra (tinggi x lebar):', height, 'x', width)

        result = function.roberts_filter(image)

        print('Matriks Piksel Hasil Roberts:')
        print(result)

        self.roberts_dialog = QDialog(self.window)
        self.roberts_dialog.setWindowTitle(
            'F4 - Edge Detection menggunakan Roberts'
        )
        self.roberts_dialog.resize(900, 700)

        layout = QVBoxLayout(self.roberts_dialog)

        dimension_label = QLabel(
            f'Ukuran hasil: {width} x {height} piksel'
        )
        layout.addWidget(dimension_label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            interpolation='bicubic'
        )

        ax.set_title('Hasil Deteksi Tepi - Roberts')
        ax.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        self.roberts_dialog.show()

    # ==================================
    # G1 - MORFOLOGI CITRA
    # ==================================

    def morphology_clicked(self, operation):
        """
        Menjalankan operasi morfologi berdasarkan menu yang dipilih.
        Citra grayscale dikonversi menjadi biner oleh function.py.
        """

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        operations = {
            'Dilasi': function.morphology_dilation,
            'Erosi': function.morphology_erosion,
            'Opening': function.morphology_opening,
            'Closing': function.morphology_closing,
            'Skeletonizing': function.morphology_skeletonizing
        }

        if operation not in operations:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Operasi morfologi tidak dikenal.'
            )
            return

        try:
            # Konversi citra grayscale menjadi biner
            binary = function.morphology_binary(image)

            # Kernel CROSS 5x5
            kernel = function.morphology_kernel()

            # Jalankan operasi yang dipilih
            result = operations[operation](image)

        except Exception as error:
            QMessageBox.critical(
                self.window,
                'Error Morfologi',
                f'Operasi {operation} gagal dilakukan.\n{error}'
            )
            return

        print('G1 - MORFOLOGI CITRA')
        print('Operasi:', operation)
        print('Ukuran citra:', width, 'x', height)
        print('Threshold:', 127)
        print('Structuring Element: MORPH_CROSS')
        print('Ukuran kernel: 5 x 5')
        print('Matriks Kernel:')
        print(kernel)
        print('Matriks Citra Biner:')
        print(binary)
        print('Matriks Hasil Morfologi:')
        print(result)

        self.show_morphology_result(
            result,
            operation,
            width,
            height
        )

    # ==================================
    # G1 - DILASI
    # ==================================

    def dilasi_clicked(self, checked=False):

        self.morphology_clicked('Dilasi')

    # ==================================
    # G1 - EROSI
    # ==================================

    def erosi_clicked(self, checked=False):

        self.morphology_clicked('Erosi')

    # ==================================
    # G1 - OPENING
    # ==================================

    def opening_clicked(self, checked=False):

        self.morphology_clicked('Opening')

    # ==================================
    # G1 - CLOSING
    # ==================================

    def closing_clicked(self, checked=False):

        self.morphology_clicked('Closing')

    # ==================================
    # G1 - SKELETONIZING
    # ==================================

    def skeletonizing_clicked(self, checked=False):

        self.morphology_clicked('Skeletonizing')

    # ==================================
    # G1 - MENAMPILKAN HASIL MORFOLOGI
    # ==================================

    def show_morphology_result(
        self,
        result,
        operation,
        width,
        height
    ):

        result = np.ascontiguousarray(
            result,
            dtype=np.uint8
        )

        dialog = QDialog(self.window)

        dialog.setWindowTitle(
            'G1 - Hasil Morfologi Citra: ' + operation
        )

        dialog.resize(900, 700)

        layout = QVBoxLayout(dialog)

        dimension_label = QLabel(
            f'Operasi: {operation} | '
            f'Ukuran hasil: {width} x {height} piksel'
        )

        layout.addWidget(dimension_label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            vmin=0,
            vmax=255,
            interpolation='nearest'
        )

        ax.set_title(
            'Hasil Morfologi Citra - ' + operation
        )

        ax.axis('off')

        figure.tight_layout()

        layout.addWidget(canvas)

        # Simpan referensi dialog agar tidak tertutup oleh garbage collector
        self.morphology_dialogs.append(dialog)

        dialog.show()

    # ==================================
    # H1 - GLOBAL THRESHOLDING
    # ==================================

    def global_thresholding(self, method, method_name):
        """
        Melakukan Global Thresholding menggunakan OpenCV.

        Parameter:
        Threshold = 127
        Max Value = 255
        """

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        # Parameter Global Thresholding
        threshold_value = 127
        max_value = 255

        # Mengambil citra grayscale
        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        # Proses Global Thresholding menggunakan OpenCV
        retval, result = cv2.threshold(
            image,
            threshold_value,
            max_value,
            method
        )

        print('H1 - GLOBAL THRESHOLDING')
        print('Metode:', method_name)
        print('Ukuran citra:', width, 'x', height)
        print('Threshold:', threshold_value)
        print('Max Value:', max_value)
        print('Nilai threshold yang dikembalikan:', retval)

        print('Matriks Citra Grayscale:')
        print(image)

        print('Matriks Hasil Global Thresholding:')
        print(result)

        # Menampilkan hasil menggunakan QDialog
        dialog = QDialog(self.window)

        dialog.setWindowTitle(
            'H1 - Global Thresholding: ' + method_name
        )

        dialog.resize(900, 700)

        layout = QVBoxLayout(dialog)

        dimension_label = QLabel(
            f'Metode: {method_name} | '
            f'Threshold: {threshold_value} | '
            f'Max Value: {max_value} | '
            f'Ukuran: {width} x {height} piksel'
        )

        layout.addWidget(dimension_label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            vmin=0,
            vmax=255,
            interpolation='nearest'
        )

        ax.set_title(
            'Hasil Global Thresholding - ' + method_name
        )

        ax.axis('off')

        figure.tight_layout()

        layout.addWidget(canvas)

        # Menyimpan referensi dialog
        self.threshold_dialogs.append(dialog)

        dialog.show()

    # ==================================
    # H1 - BINARY
    # ==================================

    def threshold_binary_clicked(self, checked=False):

        self.global_thresholding(
            cv2.THRESH_BINARY,
            'Binary'
        )

    # ==================================
    # H1 - BINARY INVERS
    # ==================================

    def threshold_binary_inv_clicked(self, checked=False):

        self.global_thresholding(
            cv2.THRESH_BINARY_INV,
            'Binary Invers'
        )

    # ==================================
    # H1 - TRUNC
    # ==================================

    def threshold_trunc_clicked(self, checked=False):

        self.global_thresholding(
            cv2.THRESH_TRUNC,
            'Trunc'
        )

    # ==================================
    # H1 - TO ZERO
    # ==================================

    def threshold_tozero_clicked(self, checked=False):

        self.global_thresholding(
            cv2.THRESH_TOZERO,
            'To Zero'
        )

    # ==================================
    # H1 - TO ZERO INVERS
    # ==================================

    def threshold_tozero_inv_clicked(self, checked=False):

        self.global_thresholding(
            cv2.THRESH_TOZERO_INV,
            'To Zero Invers'
        )

    # ==================================
    # H2 - ADAPTIVE THRESHOLDING
    # ==================================

    def adaptive_thresholding(self, method, method_name):

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        max_value = 255
        block_size = 11
        C = 2

        height, width = image.shape

        try:
            result = cv2.adaptiveThreshold(
                image,
                max_value,
                method,
                cv2.THRESH_BINARY,
                block_size,
                C
            )

        except Exception as error:
            QMessageBox.critical(
                self.window,
                'Error Adaptive Thresholding',
                str(error)
            )
            return

        print('H2 - ADAPTIVE THRESHOLDING')
        print('Metode:', method_name)
        print('Ukuran citra:', width, 'x', height)
        print('Block Size:', block_size)
        print('C:', C)
        print('Matriks Hasil:')
        print(result)

        dialog = QDialog(self.window)
        dialog.setWindowTitle(
            'H2 - Adaptive Thresholding: ' + method_name
        )
        dialog.resize(900, 700)

        layout = QVBoxLayout(dialog)

        label = QLabel(
            f'Metode: {method_name} | '
            f'Block Size: {block_size} | C: {C} | '
            f'Ukuran: {width} x {height} piksel'
        )

        layout.addWidget(label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)
        ax.imshow(
            result,
            cmap='gray',
            vmin=0,
            vmax=255,
            interpolation='nearest'
        )

        ax.set_title('Hasil Adaptive Thresholding - ' + method_name)
        ax.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        self.adaptive_threshold_dialogs.append(dialog)
        dialog.show()

    # ==================================
    # H2 - MEAN THRESHOLDING
    # ==================================

    def mean_thresholding_clicked(self, checked=False):

        self.adaptive_thresholding(
            cv2.ADAPTIVE_THRESH_MEAN_C,
            'Mean Thresholding'
        )

    # ==================================
    # H2 - GAUSSIAN THRESHOLDING
    # ==================================

    def gaussian_thresholding_clicked(self, checked=False):

        self.adaptive_thresholding(
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            'Gaussian Thresholding'
        )

    # ==================================
    # H2 - OTSU THRESHOLDING
    # ==================================

    def otsu_thresholding_clicked(self, checked=False):

        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan lakukan proses Grayscale terlebih dahulu.'
            )
            return

        # Mengambil citra grayscale
        image = np.array(
            self.gray_image_data.convert('L'),
            dtype=np.uint8
        )

        height, width = image.shape

        max_value = 255

        try:
            # Proses Otsu Thresholding
            threshold_value, result = cv2.threshold(
                image,
                0,
                max_value,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        except Exception as error:
            QMessageBox.critical(
                self.window,
                'Error Otsu Thresholding',
                str(error)
            )
            return

        print('H2 - OTSU THRESHOLDING')
        print('Ukuran citra:', width, 'x', height)
        print('Nilai threshold otomatis:', threshold_value)
        print('Max Value:', max_value)
        print('Matriks Citra Grayscale:')
        print(image)
        print('Matriks Hasil Otsu Thresholding:')
        print(result)

        # Membuat dialog hasil
        dialog = QDialog(self.window)

        dialog.setWindowTitle(
            'H2 - Otsu Thresholding'
        )

        dialog.resize(900, 700)

        layout = QVBoxLayout(dialog)

        label = QLabel(
            f'Metode: Otsu Thresholding | '
            f'Threshold: {threshold_value:.2f} | '
            f'Max Value: {max_value} | '
            f'Ukuran: {width} x {height} piksel'
        )

        layout.addWidget(label)

        figure = Figure(figsize=(8, 6))
        canvas = FigureCanvas(figure)

        ax = figure.add_subplot(111)

        ax.imshow(
            result,
            cmap='gray',
            vmin=0,
            vmax=255,
            interpolation='nearest'
        )

        ax.set_title(
            'Hasil Otsu Thresholding'
        )

        ax.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        # Menyimpan referensi dialog
        self.otsu_threshold_dialogs.append(dialog)

        dialog.show()


    # ==================================
    # H3 - IDENTIFIKASI BENTUK (CONTOUR)
    # ==================================

    def identify_shapes_clicked(self, checked=False):

        if self.original_rgb_image is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Silakan Load Image terlebih dahulu.'
            )
            return

        # Mengambil citra RGB asli
        rgb_image = np.array(
            self.original_rgb_image.convert('RGB'),
            dtype=np.uint8
        )

        height, width, channels = rgb_image.shape

        try:
            # Menjalankan identifikasi bentuk
            result, binary, shape_data = function.identify_shapes(
                rgb_image
            )

        except Exception as error:
            QMessageBox.critical(
                self.window,
                'Error H3 - Identifikasi Bentuk',
                str(error)
            )
            return

        print('H3 - IDENTIFIKASI BENTUK (CONTOUR)')
        print('Ukuran citra:', width, 'x', height)
        print('Jumlah bentuk teridentifikasi:', len(shape_data))
        print('Data hasil identifikasi:')

        for item in shape_data:
            print(
                'Bentuk:', item['shape'],
                '| Centroid:', item['centroid'],
                '| Jumlah titik:', item['vertices']
            )

        # Membuat dialog hasil
        self.shape_dialog = QDialog(self.window)

        self.shape_dialog.setWindowTitle(
            'H3 - Identifikasi Bentuk (Contour)'
        )

        self.shape_dialog.resize(1100, 650)

        layout = QVBoxLayout(self.shape_dialog)

        label = QLabel(
            f'Metode: Contour | Threshold: 127 | '
            f'Ukuran: {width} x {height} piksel | '
            f'Jumlah bentuk: {len(shape_data)}'
        )

        layout.addWidget(label)

        # Membuat tampilan dua gambar
        figure = Figure(figsize=(10, 5))
        canvas = FigureCanvas(figure)

        ax1 = figure.add_subplot(121)
        ax1.imshow(result)
        ax1.set_title('Hasil Identifikasi Bentuk')
        ax1.axis('off')

        ax2 = figure.add_subplot(122)
        ax2.imshow(
            binary,
            cmap='gray',
            vmin=0,
            vmax=255
        )
        ax2.set_title('Hasil Thresholding T = 127')
        ax2.axis('off')

        figure.tight_layout()
        layout.addWidget(canvas)

        self.shape_dialog.show()

    # ==================================
    # I1 - MEMBUKA DIALOG COLOR TRACKING
    # ==================================

    def color_tracking_clicked(self, checked=False):

        # Cegah dialog terbuka lebih dari satu kali
        if (
                self.color_tracking_dialog is not None
                and self.color_tracking_dialog.isVisible()
        ):
            self.color_tracking_dialog.raise_()
            self.color_tracking_dialog.activateWindow()
            return

        self.color_tracking_dialog = QDialog(self.window)

        self.color_tracking_dialog.setWindowTitle(
            'I1 - Color Tracking'
        )

        self.color_tracking_dialog.resize(1200, 650)

        layout = QVBoxLayout(
            self.color_tracking_dialog
        )

        # ==================================
        # PILIH WARNA
        # ==================================

        label_color = QLabel(
            'Pilih warna objek yang akan dideteksi:'
        )

        layout.addWidget(label_color)

        self.color_tracking_combo = QComboBox()

        self.color_tracking_combo.addItems([
            'Blue',
            'Green',
            'Red',
            'Yellow'
        ])

        layout.addWidget(
            self.color_tracking_combo
        )

        # ==================================
        # STATUS DETEKSI
        # ==================================

        self.color_tracking_status = QLabel(
            'Status: Kamera belum dijalankan'
        )

        layout.addWidget(
            self.color_tracking_status
        )

        self.color_tracking_count_label = QLabel(
            'Jumlah piksel terdeteksi: 0'
        )

        layout.addWidget(
            self.color_tracking_count_label
        )

        # ==================================
        # TOMBOL KAMERA
        # ==================================

        button_layout = QHBoxLayout()

        self.button_start_tracking = QPushButton(
            'Mulai Kamera'
        )

        self.button_stop_tracking = QPushButton(
            'Berhenti'
        )

        self.button_stop_tracking.setEnabled(False)

        button_layout.addWidget(
            self.button_start_tracking
        )

        button_layout.addWidget(
            self.button_stop_tracking
        )

        layout.addLayout(button_layout)

        # ==================================
        # TAMPILAN FRAME, MASK, RESULT
        # ==================================

        image_layout = QHBoxLayout()

        self.color_tracking_labels = []

        titles = [
            'Frame Kamera',
            'Mask',
            'Result'
        ]

        for title in titles:
            image_column = QVBoxLayout()

            title_label = QLabel(title)

            title_label.setAlignment(
                Qt.AlignCenter
            )

            image_label = QLabel(
                'Kamera belum dijalankan'
            )

            image_label.setAlignment(
                Qt.AlignCenter
            )

            image_label.setMinimumSize(
                330,
                350
            )

            image_label.setStyleSheet(
                'QLabel {'
                'background-color: black;'
                'color: white;'
                'border: 1px solid gray;'
                '}'
            )

            image_column.addWidget(title_label)
            image_column.addWidget(image_label)

            image_layout.addLayout(image_column)

            self.color_tracking_labels.append(
                image_label
            )

        layout.addLayout(image_layout)

        # ==================================
        # TIMER
        # ==================================

        self.color_tracking_timer = QTimer(
            self.color_tracking_dialog
        )

        self.color_tracking_timer.timeout.connect(
            self.update_color_tracking
        )

        # ==================================
        # EVENT TOMBOL
        # ==================================

        self.button_start_tracking.clicked.connect(
            self.start_color_tracking
        )

        self.button_stop_tracking.clicked.connect(
            self.stop_color_tracking
        )

        # Hentikan kamera ketika dialog ditutup
        self.color_tracking_dialog.finished.connect(
            self.stop_color_tracking
        )

        self.color_tracking_dialog.show()

    # ==================================
    # I1 - MEMULAI KAMERA
    # ==================================

    def start_color_tracking(self, checked=False):

        if self.color_tracking_cap is not None:
            return

        try:

            self.color_tracking_cap = cv2.VideoCapture(0)

            if not self.color_tracking_cap.isOpened():
                self.color_tracking_cap.release()
                self.color_tracking_cap = None

                QMessageBox.critical(
                    self.color_tracking_dialog,
                    'Error Kamera',
                    'Kamera tidak dapat dibuka. '
                    'Periksa koneksi dan izin akses kamera.'
                )

                return

            self.color_tracking_timer.start(30)

            self.button_start_tracking.setEnabled(False)
            self.button_stop_tracking.setEnabled(True)

            self.color_tracking_status.setText(
                'Status: Kamera aktif'
            )

        except Exception as error:

            self.stop_color_tracking()

            QMessageBox.critical(
                self.window,
                'Error Color Tracking',
                str(error)
            )

    # ==================================
    # I1 - RENTANG WARNA HSV
    # ==================================

    def get_color_tracking_range(self):

        selected_color = (
            self.color_tracking_combo.currentText()
        )

        color_ranges = {

            'Blue': {
                'lower': np.array(
                    [100, 100, 50],
                    dtype=np.uint8
                ),
                'upper': np.array(
                    [130, 255, 255],
                    dtype=np.uint8
                ),
                'additional': None
            },

            'Green': {
                'lower': np.array(
                    [35, 80, 50],
                    dtype=np.uint8
                ),
                'upper': np.array(
                    [85, 255, 255],
                    dtype=np.uint8
                ),
                'additional': None
            },

            'Red': {
                'lower': np.array(
                    [0, 100, 50],
                    dtype=np.uint8
                ),
                'upper': np.array(
                    [10, 255, 255],
                    dtype=np.uint8
                ),
                'additional': [
                    (
                        np.array(
                            [170, 100, 50],
                            dtype=np.uint8
                        ),
                        np.array(
                            [179, 255, 255],
                            dtype=np.uint8
                        )
                    )
                ]
            },

            'Yellow': {
                'lower': np.array(
                    [20, 100, 50],
                    dtype=np.uint8
                ),
                'upper': np.array(
                    [35, 255, 255],
                    dtype=np.uint8
                ),
                'additional': None
            }
        }

        return color_ranges[selected_color]

    # ==================================
    # I1 - MENAMPILKAN CITRA PADA QLABEL
    # ==================================

    def display_tracking_image(
            self,
            image,
            label,
            is_mask=False
    ):

        if image is None:
            return

        if is_mask:

            image = np.ascontiguousarray(image)

            height, width = image.shape

            qimage = QImage(
                image.data,
                width,
                height,
                width,
                QImage.Format_Grayscale8
            ).copy()

        else:

            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            rgb_image = np.ascontiguousarray(
                rgb_image
            )

            height, width, channels = rgb_image.shape

            bytes_per_line = channels * width

            qimage = QImage(
                rgb_image.data,
                width,
                height,
                bytes_per_line,
                QImage.Format_RGB888
            ).copy()

        pixmap = QPixmap.fromImage(qimage)

        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    # ==================================
    # I1 - UPDATE FRAME COLOR TRACKING
    # ==================================

    def update_color_tracking(self):

        if self.color_tracking_cap is None:
            return

        try:

            # Membaca frame kamera
            ret, frame = self.color_tracking_cap.read()

            if not ret or frame is None:
                self.stop_color_tracking()

                QMessageBox.warning(
                    self.window,
                    'Peringatan Kamera',
                    'Frame kamera gagal dibaca.'
                )

                return

            # Mengambil rentang HSV berdasarkan pilihan warna
            color_range = self.get_color_tracking_range()

            lower_color = color_range['lower']
            upper_color = color_range['upper']
            additional_ranges = color_range['additional']

            # Menjalankan proses Color Tracking
            hsv, mask, result = function.color_tracking(
                frame,
                lower_color,
                upper_color,
                additional_ranges
            )

            # Menghitung jumlah piksel yang terdeteksi
            detected_pixels = cv2.countNonZero(mask)

            # Menghitung total piksel frame
            total_pixels = mask.shape[0] * mask.shape[1]

            percentage = (
                                 detected_pixels / total_pixels
                         ) * 100

            selected_color = (
                self.color_tracking_combo.currentText()
            )

            # Menampilkan informasi status
            self.color_tracking_status.setText(
                f'Status: Kamera aktif | Warna: {selected_color}'
            )

            self.color_tracking_count_label.setText(
                f'Piksel terdeteksi: {detected_pixels} '
                f'({percentage:.2f}%)'
            )

            # Menampilkan frame kamera
            self.display_tracking_image(
                frame,
                self.color_tracking_labels[0]
            )

            # Menampilkan mask
            self.display_tracking_image(
                mask,
                self.color_tracking_labels[1],
                is_mask=True
            )

            # Menampilkan result
            self.display_tracking_image(
                result,
                self.color_tracking_labels[2]
            )

        except Exception as error:

            self.stop_color_tracking()

            QMessageBox.critical(
                self.window,
                'Error Color Tracking',
                str(error)
            )

    # ==================================
    # I1 - MENGHENTIKAN KAMERA
    # ==================================

    def stop_color_tracking(self, checked=False):

        # Menghentikan timer
        if self.color_tracking_timer is not None:
            self.color_tracking_timer.stop()

        # Melepaskan kamera
        if self.color_tracking_cap is not None:
            self.color_tracking_cap.release()

            self.color_tracking_cap = None

        # Memperbarui tombol
        if self.button_start_tracking is not None:
            self.button_start_tracking.setEnabled(True)

        if self.button_stop_tracking is not None:
            self.button_stop_tracking.setEnabled(False)

        # Memperbarui status
        if self.color_tracking_status is not None:
            self.color_tracking_status.setText(
                'Status: Kamera dihentikan'
            )

        if self.color_tracking_count_label is not None:
            self.color_tracking_count_label.setText(
                'Piksel terdeteksi: 0'
            )

        # Membersihkan tampilan
        for label in self.color_tracking_labels:
            label.clear()
            label.setText('Kamera dihentikan')

    # ==========================================
    # I2 - COLOR PICKER
    # ==========================================

    def color_picker_clicked(self):
        """Membuka dialog Color Picker."""

        self.color_picker_dialog = QDialog(self.window)
        self.color_picker_dialog.setWindowTitle("I2 - Color Picker")
        self.color_picker_dialog.resize(1100, 750)

        main_layout = QVBoxLayout(self.color_picker_dialog)

        # ==================================
        # TAMPILAN GAMBAR
        # ==================================

        image_layout = QHBoxLayout()

        self.color_picker_labels = []

        image_titles = [
            "Camera Frame",
            "Mask",
            "Color Picker Result"
        ]

        for title in image_titles:
            column = QVBoxLayout()

            title_label = QLabel(title)
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            image_label = QLabel()
            image_label.setFixedSize(340, 250)
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setStyleSheet(
                "border: 1px solid gray;"
                "background-color: black;"
            )

            column.addWidget(title_label)
            column.addWidget(image_label)

            image_layout.addLayout(column)

            self.color_picker_labels.append(image_label)

        main_layout.addLayout(image_layout)

        # ==================================
        # PENGATURAN HSV
        # ==================================

        hsv_layout = QFormLayout()

        self.color_picker_sliders = {}
        self.color_picker_value_labels = {}

        hsv_settings = [
            ("Lower H", "lower_h", 0, 179, 0),
            ("Lower S", "lower_s", 0, 255, 100),
            ("Lower V", "lower_v", 0, 255, 100),
            ("Upper H", "upper_h", 0, 179, 179),
            ("Upper S", "upper_s", 0, 255, 255),
            ("Upper V", "upper_v", 0, 255, 255)
        ]

        for title, key, minimum, maximum, default in hsv_settings:
            row_layout = QHBoxLayout()

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(minimum)
            slider.setMaximum(maximum)
            slider.setValue(default)

            value_label = QLabel(str(default))
            value_label.setFixedWidth(40)

            slider.valueChanged.connect(
                lambda value, k=key:
                self.color_picker_value_labels[k].setText(str(value))
            )

            self.color_picker_sliders[key] = slider
            self.color_picker_value_labels[key] = value_label

            row_layout.addWidget(slider)
            row_layout.addWidget(value_label)

            hsv_layout.addRow(title, row_layout)

        main_layout.addLayout(hsv_layout)

        # ==================================
        # TOMBOL START DAN STOP
        # ==================================

        button_layout = QHBoxLayout()

        self.button_start_picker = QPushButton("Start Camera")
        self.button_stop_picker = QPushButton("Stop Camera")

        self.button_stop_picker.setEnabled(False)

        button_layout.addWidget(self.button_start_picker)
        button_layout.addWidget(self.button_stop_picker)

        main_layout.addLayout(button_layout)

        self.button_start_picker.clicked.connect(
            self.start_color_picker
        )

        self.button_stop_picker.clicked.connect(
            self.stop_color_picker
        )

        self.color_picker_dialog.finished.connect(
            lambda: self.stop_color_picker()
        )

        self.color_picker_dialog.show()

    def start_color_picker(self):
        """Mengaktifkan kamera Color Picker."""

        if self.color_picker_cap is not None:
            return

        self.color_picker_cap = cv2.VideoCapture(0)

        if not self.color_picker_cap.isOpened():
            QMessageBox.warning(
                self.color_picker_dialog,
                "Camera Error",
                "Kamera tidak dapat dibuka."
            )

            self.color_picker_cap.release()
            self.color_picker_cap = None
            return

        self.color_picker_timer = QTimer(self.color_picker_dialog)

        self.color_picker_timer.timeout.connect(
            self.update_color_picker
        )

        self.color_picker_timer.start(30)

        self.button_start_picker.setEnabled(False)
        self.button_stop_picker.setEnabled(True)

    def update_color_picker(self):
        """Membaca kamera dan memproses warna berdasarkan HSV."""

        if self.color_picker_cap is None:
            return

        ret, frame = self.color_picker_cap.read()

        if not ret:
            return

        # Mengambil nilai Lower HSV
        lower_color = np.array([
            self.color_picker_sliders["lower_h"].value(),
            self.color_picker_sliders["lower_s"].value(),
            self.color_picker_sliders["lower_v"].value()
        ], dtype=np.uint8)

        # Mengambil nilai Upper HSV
        upper_color = np.array([
            self.color_picker_sliders["upper_h"].value(),
            self.color_picker_sliders["upper_s"].value(),
            self.color_picker_sliders["upper_v"].value()
        ], dtype=np.uint8)

        # Pemrosesan Color Picker
        hsv, mask, result = function.color_tracking(
            frame,
            lower_color,
            upper_color
        )

        # Menampilkan frame kamera
        self.display_color_picker_image(
            frame,
            self.color_picker_labels[0]
        )

        # Menampilkan mask
        self.display_color_picker_image(
            mask,
            self.color_picker_labels[1],
            is_mask=True
        )

        # Menampilkan hasil deteksi warna
        self.display_color_picker_image(
            result,
            self.color_picker_labels[2]
        )

    def display_color_picker_image(
            self,
            image,
            label,
            is_mask=False
    ):
        """Menampilkan gambar pada QLabel."""

        if image is None:
            return

        if is_mask:
            height, width = image.shape

            qimage = QImage(
                image.data,
                width,
                height,
                image.strides[0],
                QImage.Format.Format_Grayscale8
            )

        else:
            image_rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            height, width, channel = image_rgb.shape

            qimage = QImage(
                image_rgb.data,
                width,
                height,
                image_rgb.strides[0],
                QImage.Format.Format_RGB888
            )

        pixmap = QPixmap.fromImage(qimage)

        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

    def stop_color_picker(self):
        """Menghentikan kamera Color Picker."""

        if self.color_picker_timer is not None:
            self.color_picker_timer.stop()
            self.color_picker_timer = None

        if self.color_picker_cap is not None:
            self.color_picker_cap.release()
            self.color_picker_cap = None

        if self.button_start_picker is not None:
            self.button_start_picker.setEnabled(True)

        if self.button_stop_picker is not None:
            self.button_stop_picker.setEnabled(False)

        for label in self.color_picker_labels:
            label.clear()


    def object_detection_clicked(self):
        self.object_detection_dialog = QDialog(self.window)
        self.object_detection_dialog.setWindowTitle("Object Detection - Haar Cascade")
        self.object_detection_dialog.resize(800, 600)

        layout = QVBoxLayout()

        # Tombol Open Video dan Load Classifier
        button_layout = QHBoxLayout()

        button_open_video = QPushButton("Open Video")
        button_load_classifier = QPushButton("Load Classifier")

        button_layout.addWidget(button_open_video)
        button_layout.addWidget(button_load_classifier)

        layout.addLayout(button_layout)

        # Tampilan video
        self.object_detection_video_label = QLabel("Silakan buka video CCTV")
        self.object_detection_video_label.setAlignment(Qt.AlignCenter)
        self.object_detection_video_label.setMinimumSize(640, 360)
        self.object_detection_video_label.setStyleSheet(
            "background-color: black; color: white;"
        )

        layout.addWidget(self.object_detection_video_label)

        # Status dan jumlah objek
        self.object_detection_status_label = QLabel("Status: Menunggu video")
        self.object_detection_count_label = QLabel("Jumlah mobil terdeteksi: 0")

        layout.addWidget(self.object_detection_status_label)
        layout.addWidget(self.object_detection_count_label)

        # Tombol Start dan Stop
        control_layout = QHBoxLayout()

        self.object_detection_button_start = QPushButton("Start Detection")
        self.object_detection_button_stop = QPushButton("Stop Detection")

        control_layout.addWidget(self.object_detection_button_start)
        control_layout.addWidget(self.object_detection_button_stop)

        layout.addLayout(control_layout)

        self.object_detection_dialog.setLayout(layout)

        # Hubungkan tombol
        button_open_video.clicked.connect(self.open_object_detection_video)
        button_load_classifier.clicked.connect(self.load_object_detection_classifier)

        self.object_detection_button_start.clicked.connect(self.start_object_detection)
        self.object_detection_button_stop.clicked.connect(self.stop_object_detection)

        # Timer video
        self.object_detection_timer = QTimer(self.object_detection_dialog)
        self.object_detection_timer.timeout.connect(self.update_object_detection)

        self.object_detection_dialog.finished.connect(
            lambda _: self.stop_object_detection()
        )

        self.object_detection_dialog.exec()


    def open_object_detection_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self.object_detection_dialog,
            "Pilih Video CCTV",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )

        if file_path:
            self.object_detection_video_path = file_path
            self.object_detection_status_label.setText(
                "Status: Video berhasil dipilih"
            )

    def load_object_detection_classifier(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self.object_detection_dialog,
            "Pilih Haar Cascade Classifier",
            "",
            "XML Files (*.xml)"
        )

        if file_path:
            cascade = cv2.CascadeClassifier(file_path)

            if cascade.empty():
                QMessageBox.warning(
                    self.object_detection_dialog,
                    "Error",
                    "File XML gagal dimuat!"
                )
                return

            self.car_cascade = cascade
            QMessageBox.information(
                self.object_detection_dialog,
                "Berhasil",
                "File XML berhasil dimuat!"
            )

            if cascade.empty():
                QMessageBox.warning(
                    self.object_detection_dialog,
                    "Classifier Error",
                    "File Haar Cascade tidak dapat dimuat."
                )
                return

            self.object_detection_cascade = cascade

            self.object_detection_status_label.setText(
                "Status: Classifier berhasil dimuat"
            )


    def start_object_detection(self):
        if not self.object_detection_video_path:
            QMessageBox.warning(
                self.object_detection_dialog,
                "Video Belum Dipilih",
                "Silakan pilih video terlebih dahulu."
            )
            return

        if self.object_detection_cascade is None:
            QMessageBox.warning(
                self.object_detection_dialog,
                "Classifier Belum Dimuat",
                "Silakan load file XML terlebih dahulu."
            )
            return

        self.stop_object_detection()

        self.object_detection_cap = cv2.VideoCapture(
            self.object_detection_video_path
        )

        if not self.object_detection_cap.isOpened():
            QMessageBox.warning(
                self.object_detection_dialog,
                "Video Error",
                "Video tidak dapat dibuka."
            )
            self.object_detection_cap.release()
            self.object_detection_cap = None
            return

        self.object_detection_status_label.setText(
            "Status: Detection berjalan"
        )

        self.object_detection_timer.start(30)


    def update_object_detection(self):
        if self.object_detection_cap is None:
            return

        ret, frame = self.object_detection_cap.read()

        if not ret:
            self.stop_object_detection()
            self.object_detection_status_label.setText(
                "Status: Video selesai"
            )
            return

        # BGR ke Grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Deteksi mobil
        cars = self.object_detection_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3
        )

        # Gambar bounding box
        for (x, y, w, h) in cars:
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Car",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # Tampilkan jumlah mobil
        self.object_detection_count_label.setText(
            f"Jumlah mobil terdeteksi: {len(cars)}"
        )

        # BGR ke RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        height, width, channel = rgb_frame.shape
        bytes_per_line = channel * width

        q_image = QImage(
            rgb_frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(q_image)

        self.object_detection_video_label.setPixmap(
            pixmap.scaled(
                self.object_detection_video_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )


    def stop_object_detection(self):
        if self.object_detection_timer is not None:
            self.object_detection_timer.stop()

        if self.object_detection_cap is not None:
            self.object_detection_cap.release()
            self.object_detection_cap = None

        if self.object_detection_count_label is not None:
            self.object_detection_count_label.setText(
                "Jumlah mobil terdeteksi: 0"
            )


    # ==================================
    # SAVE IMAGE
    # ==================================

    def save_image(self, checked=False):
        if self.gray_image_data is None:
            QMessageBox.warning(
                self.window,
                'Peringatan',
                'Belum ada hasil Grayscale untuk disimpan.'
            )
            return

        filename, _ = QFileDialog.getSaveFileName(
            self.window,
            'Simpan Gambar',
            'hasil_citra.png',
            'PNG Files (*.png);;JPEG Files (*.jpg *.jpeg)'
        )

        if filename:
            self.gray_image_data.save(filename)

            QMessageBox.information(
                self.window,
                'Berhasil',
                'Gambar berhasil disimpan.'
            )


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = ShowImage()
    sys.exit(app.exec())