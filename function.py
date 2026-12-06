
import numpy as np
import cv2


# ==================================
# D1 - KONVOLUSI
# ==================================


def konvolusi(X, F):

    X = np.asarray(X, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)

    tinggi, lebar = X.shape
    m, n = F.shape

    hasil = np.zeros((tinggi, lebar), dtype=np.float64)

    tengah_m = m // 2
    tengah_n = n // 2

    for i in range(tinggi):
        for j in range(lebar):

            # Batas area kernel pada gambar
            i_awal = i - tengah_m
            j_awal = j - tengah_n

            i_akhir = i_awal + m
            j_akhir = j_awal + n

            # Lewati bagian yang keluar dari batas gambar
            if (i_awal < 0 or j_awal < 0 or
                i_akhir > tinggi or j_akhir > lebar):
                continue

            region = X[i_awal:i_akhir, j_awal:j_akhir]

            hasil[i, j] = np.sum(region * F)

    hasil = np.clip(hasil, 0, 255).astype(np.uint8)

    return hasil


# ==================================
# D2 - MEAN FILTER
# ==================================

def mean_filter(X, F):

    return konvolusi(X, F)



# ==================================
# D2 - MEAN FILTER
# ==================================

def mean_filter(X, F):

    return konvolusi(X, F)


# ==================================
# D3 - GAUSSIAN FILTER
# ==================================

def gaussian_kernel(size=3, sigma=1.0):

    if size <= 0 or size % 2 == 0:
        raise ValueError(
            'Ukuran kernel harus bilangan ganjil positif.'
        )

    if sigma <= 0:
        raise ValueError(
            'Sigma harus lebih besar dari 0.'
        )

    ax = np.arange(-(size // 2), size // 2 + 1)

    xx, yy = np.meshgrid(ax, ax)

    kernel = np.exp(
        -(xx ** 2 + yy ** 2) / (2 * sigma ** 2)
    )

    kernel = kernel / np.sum(kernel)

    return kernel


def gaussian_filter(image, size=3, sigma=1.0):

    image = np.asarray(image, dtype=np.float64)

    kernel = gaussian_kernel(size, sigma)

    tinggi, lebar = image.shape

    pad = size // 2

    hasil = np.zeros((tinggi, lebar), dtype=np.float64)

    for i in range(pad, tinggi - pad):
        for j in range(pad, lebar - pad):

            region = image[
                i - pad:i + pad + 1,
                j - pad:j + pad + 1
            ]

            hasil[i, j] = np.sum(region * kernel)

    hasil = np.clip(hasil, 0, 255).astype(np.uint8)

    return hasil


# ==================================
# D4 - SHARPENING FILTER
# ==================================

def sharpening_kernel(kernel_index=1):

    kernels = {

        1: np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ]),

        2: np.array([
            [-1, -1, -1],
            [-1, 9, -1],
            [-1, -1, -1]
        ]),

        3: np.array([
            [1, -2, 1],
            [-2, 5, -2],
            [1, -2, 1]
        ]),

        4: np.array([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ]),

        5: np.array([
            [-1, 0, -1],
            [0, 5, 0],
            [-1, 0, -1]
        ]),

        6: np.array([
            [1, -2, 1],
            [-2, 4, -2],
            [1, -2, 1]
        ])
    }

    if kernel_index not in kernels:
        raise ValueError(
            'Kernel sharpening harus antara 1 sampai 6.'
        )

    return kernels[kernel_index]


def sharpening_filter(image, kernel_index=1):

    kernel = sharpening_kernel(kernel_index)

    return konvolusi(image, kernel)


# ==================================
# D5 - MEDIAN FILTER
# ==================================

def median_filter(image, size=7):

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            'Median filter membutuhkan gambar grayscale 2D.'
        )

    if size <= 0 or size % 2 == 0:
        raise ValueError(
            'Ukuran kernel harus bilangan ganjil positif.'
        )

    tinggi, lebar = image.shape

    pad = size // 2

    hasil = image.copy()

    for i in range(pad, tinggi - pad):
        for j in range(pad, lebar - pad):

            region = image[
                i - pad:i + pad + 1,
                j - pad:j + pad + 1
            ]

            hasil[i, j] = np.median(region)

    return hasil.astype(np.uint8)


# ==================================
# D6 - MAX FILTER
# ==================================

def max_filter(image, size=7):

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            'Max filter membutuhkan gambar grayscale 2D.'
        )

    if size <= 0 or size % 2 == 0:
        raise ValueError(
            'Ukuran kernel harus bilangan ganjil positif.'
        )

    tinggi, lebar = image.shape

    pad = size // 2

    hasil = image.copy()

    for i in range(pad, tinggi - pad):
        for j in range(pad, lebar - pad):

            region = image[
                i - pad:i + pad + 1,
                j - pad:j + pad + 1
            ]

            hasil[i, j] = np.max(region)

    return hasil.astype(np.uint8)


# ==================================
# F1 - SOBEL EDGE DETECTION
# ==================================

def sobel_filter(image):

    image = np.asarray(
        image,
        dtype=np.float64
    )

    if image.ndim != 2:
        raise ValueError(
            'Sobel filter membutuhkan gambar grayscale 2D.'
        )

    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float64)

    gx = konvolusi(image, sobel_x).astype(np.float64)
    gy = konvolusi(image, sobel_y).astype(np.float64)

    gradient = np.sqrt(gx ** 2 + gy ** 2)

    max_gradient = np.max(gradient)

    if max_gradient > 0:
        result = (gradient / max_gradient) * 255
    else:
        result = gradient

    result = np.clip(
        result,
        0,
        255
    ).astype(np.uint8)

    return result


# ==================================
# F1 - PREWITT EDGE DETECTION
# ==================================

def prewitt_filter(image):

    image = np.asarray(
        image,
        dtype=np.float64
    )

    if image.ndim != 2:
        raise ValueError(
            'Prewitt filter membutuhkan gambar grayscale 2D.'
        )

    prewitt_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float64)

    prewitt_y = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ], dtype=np.float64)

    tinggi, lebar = image.shape

    gx = np.zeros((tinggi, lebar), dtype=np.float64)
    gy = np.zeros((tinggi, lebar), dtype=np.float64)

    for i in range(1, tinggi - 1):
        for j in range(1, lebar - 1):

            region = image[
                i - 1:i + 2,
                j - 1:j + 2
            ]

            gx[i, j] = np.sum(region * prewitt_x)
            gy[i, j] = np.sum(region * prewitt_y)

    gradient = np.sqrt(gx ** 2 + gy ** 2)

    max_gradient = np.max(gradient)

    if max_gradient > 0:
        result = (gradient / max_gradient) * 255
    else:
        result = gradient

    result = np.clip(
        result,
        0,
        255
    ).astype(np.uint8)

    return result


# ==================================
# F1 - ROBERTS EDGE DETECTION
# ==================================

def roberts_filter(image):

    image = np.asarray(
        image,
        dtype=np.float64
    )

    if image.ndim != 2:
        raise ValueError(
            'Roberts filter membutuhkan gambar grayscale 2D.'
        )

    roberts_x = np.array([
        [1, 0],
        [0, -1]
    ], dtype=np.float64)

    roberts_y = np.array([
        [0, 1],
        [-1, 0]
    ], dtype=np.float64)

    tinggi, lebar = image.shape

    gx = np.zeros((tinggi, lebar), dtype=np.float64)
    gy = np.zeros((tinggi, lebar), dtype=np.float64)

    for i in range(tinggi - 1):
        for j in range(lebar - 1):

            region = image[
                i:i + 2,
                j:j + 2
            ]

            gx[i, j] = np.sum(region * roberts_x)
            gy[i, j] = np.sum(region * roberts_y)

    gradient = np.sqrt(gx ** 2 + gy ** 2)

    max_gradient = np.max(gradient)

    if max_gradient > 0:
        result = (gradient / max_gradient) * 255
    else:
        result = gradient

    result = np.clip(
        result,
        0,
        255
    ).astype(np.uint8)

    return result


# ==================================
# F2 - CANNY EDGE DETECTION
# ==================================

def canny_filter(image, low_threshold=50, high_threshold=150):

    image = np.asarray(image, dtype=np.float64)

    if image.ndim != 2:
        raise ValueError(
            'Canny filter membutuhkan gambar grayscale 2D.'
        )

    if low_threshold < 0 or high_threshold <= low_threshold:
        raise ValueError(
            'Threshold harus positif dan low threshold lebih kecil dari high threshold.'
        )

    tinggi, lebar = image.shape

    # LANGKAH 1 - REDUKSI NOISE
    gauss = gaussian_kernel(size=5, sigma=1.4)

    smooth = np.zeros((tinggi, lebar), dtype=np.float64)

    for i in range(2, tinggi - 2):
        for j in range(2, lebar - 2):

            region = image[
                i - 2:i + 3,
                j - 2:j + 3
            ]

            smooth[i, j] = np.sum(region * gauss)

    # LANGKAH 2 - FINDING GRADIENT
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float64)

    gx = np.zeros((tinggi, lebar), dtype=np.float64)
    gy = np.zeros((tinggi, lebar), dtype=np.float64)

    for i in range(1, tinggi - 1):
        for j in range(1, lebar - 1):

            region = smooth[
                i - 1:i + 2,
                j - 1:j + 2
            ]

            gx[i, j] = np.sum(region * sobel_x)
            gy[i, j] = np.sum(region * sobel_y)

    gradient = np.sqrt(gx ** 2 + gy ** 2)

    theta = np.rad2deg(
        np.arctan2(gy, gx)
    )

    theta = (theta + 180) % 180

    # LANGKAH 3 - NON-MAXIMUM SUPPRESSION
    nms = np.zeros((tinggi, lebar), dtype=np.float64)

    for i in range(1, tinggi - 1):
        for j in range(1, lebar - 1):

            angle = theta[i, j]
            current = gradient[i, j]

            if (angle < 22.5) or (angle >= 157.5):
                neighbor1 = gradient[i, j - 1]
                neighbor2 = gradient[i, j + 1]

            elif 22.5 <= angle < 67.5:
                neighbor1 = gradient[i - 1, j + 1]
                neighbor2 = gradient[i + 1, j - 1]

            elif 67.5 <= angle < 112.5:
                neighbor1 = gradient[i - 1, j]
                neighbor2 = gradient[i + 1, j]

            else:
                neighbor1 = gradient[i - 1, j - 1]
                neighbor2 = gradient[i + 1, j + 1]

            if current >= neighbor1 and current >= neighbor2:
                nms[i, j] = current
            else:
                nms[i, j] = 0

    # LANGKAH 4 - HYSTERESIS THRESHOLDING
    weak = 75
    strong = 255

    result = np.zeros((tinggi, lebar), dtype=np.uint8)

    strong_i, strong_j = np.where(nms >= high_threshold)

    weak_i, weak_j = np.where(
        (nms >= low_threshold) &
        (nms < high_threshold)
    )

    result[strong_i, strong_j] = strong
    result[weak_i, weak_j] = weak

    stack = list(zip(strong_i, strong_j))

    while stack:

        i, j = stack.pop()

        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:

                if di == 0 and dj == 0:
                    continue

                ni = i + di
                nj = j + dj

                if (
                    0 <= ni < tinggi and
                    0 <= nj < lebar and
                    result[ni, nj] == weak
                ):

                    result[ni, nj] = strong
                    stack.append((ni, nj))

    result[result != strong] = 0

    return result


# ==================================
# G1 - MORFOLOGI CITRA
# ==================================

def morphology_binary(image):

    if image is None:
        raise ValueError(
            'Citra tidak boleh kosong.'
        )

    image = np.asarray(image)

    if image.ndim == 3:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    if image.ndim != 2:
        raise ValueError(
            'Morfologi membutuhkan gambar grayscale 2D.'
        )

    image = image.astype(np.uint8)

    _, binary = cv2.threshold(
        image,
        127,
        255,
        cv2.THRESH_BINARY
    )

    return binary


# ==================================
# STRUCTURING ELEMENT
# CROSS 5x5
# ==================================

def morphology_kernel():

    kernel = cv2.getStructuringElement(
        cv2.MORPH_CROSS,
        (5, 5)
    )

    return kernel


# ==================================
# G1.1 - DILASI
# ==================================

def morphology_dilation(image):

    binary = morphology_binary(image)

    kernel = morphology_kernel()

    result = cv2.dilate(
        binary,
        kernel
    )

    return result


# ==================================
# G1.2 - EROSI
# ==================================

def morphology_erosion(image):

    binary = morphology_binary(image)

    kernel = morphology_kernel()

    result = cv2.erode(
        binary,
        kernel
    )

    return result


# ==================================
# G1.3 - OPENING
# ==================================

def morphology_opening(image):

    binary = morphology_binary(image)

    kernel = morphology_kernel()

    result = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    return result


# ==================================
# G1.4 - CLOSING
# ==================================

def morphology_closing(image):

    binary = morphology_binary(image)

    kernel = morphology_kernel()

    result = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    return result


# ==================================
# G1.5 - SKELETONIZING
# ZHANG-SUEN THINNING
# ==================================

def morphology_skeletonizing(image):

    binary = morphology_binary(image)

    if not hasattr(cv2, 'ximgproc'):
        raise RuntimeError(
            'cv2.ximgproc tidak tersedia. '
            'Silakan install opencv-contrib-python.'
        )

    if not hasattr(cv2.ximgproc, 'thinning'):
        raise RuntimeError(
            'Fungsi thinning tidak tersedia pada OpenCV.'
        )

    result = cv2.ximgproc.thinning(
        binary,
        thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
    )

    return result


# ==================================
# H1 - GLOBAL THRESHOLDING
# ==================================

def global_threshold_binary(image, threshold=127, max_value=255):

    image = np.asarray(image, dtype=np.uint8)

    if image.ndim != 2:
        raise ValueError(
            'Global Thresholding membutuhkan gambar grayscale 2D.'
        )

    _, result = cv2.threshold(
        image,
        threshold,
        max_value,
        cv2.THRESH_BINARY
    )

    return result


# ==================================
# H1.1 - BINARY
# ==================================

def global_threshold_binary_inv(image, threshold=127, max_value=255):

    image = np.asarray(image, dtype=np.uint8)

    if image.ndim != 2:
        raise ValueError(
            'Global Thresholding membutuhkan gambar grayscale 2D.'
        )

    _, result = cv2.threshold(
        image,
        threshold,
        max_value,
        cv2.THRESH_BINARY_INV
    )

    return result


# ==================================
# H1.2 - TRUNC
# ==================================

def global_threshold_trunc(image, threshold=127, max_value=255):

    image = np.asarray(image, dtype=np.uint8)

    if image.ndim != 2:
        raise ValueError(
            'Global Thresholding membutuhkan gambar grayscale 2D.'
        )

    _, result = cv2.threshold(
        image,
        threshold,
        max_value,
        cv2.THRESH_TRUNC
    )

    return result


# ==================================
# H1.3 - TO ZERO
# ==================================

def global_threshold_tozero(image, threshold=127, max_value=255):

    image = np.asarray(image, dtype=np.uint8)

    if image.ndim != 2:
        raise ValueError(
            'Global Thresholding membutuhkan gambar grayscale 2D.'
        )

    _, result = cv2.threshold(
        image,
        threshold,
        max_value,
        cv2.THRESH_TOZERO
    )

    return result


# ==================================
# H1.4 - TO ZERO INVERS
# ==================================

def global_threshold_tozero_inv(image, threshold=127, max_value=255):

    image = np.asarray(image, dtype=np.uint8)

    if image.ndim != 2:
        raise ValueError(
            'Global Thresholding membutuhkan gambar grayscale 2D.'
        )

    _, result = cv2.threshold(
        image,
        threshold,
        max_value,
        cv2.THRESH_TOZERO_INV
    )

    return result



# ==================================
# H3 - IDENTIFIKASI BENTUK (CONTOUR)
# ==================================

def identify_shapes(rgb_image):

    if rgb_image is None:
        raise ValueError('Citra tidak boleh kosong.')

    # Konversi RGB ke grayscale
    gray = cv2.cvtColor(
        np.asarray(rgb_image),
        cv2.COLOR_RGB2GRAY
    )

    # Threshold T = 127
    # THRESH_BINARY_INV digunakan untuk objek gelap
    # dengan latar belakang putih
    _, binary = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Ekstraksi kontur
    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE
    )

    # Salin citra untuk menggambar hasil
    result = np.asarray(rgb_image).copy()

    shape_data = []

    for contour in contours:

        # Abaikan kontur yang terlalu kecil
        area = cv2.contourArea(contour)

        if area < 100:
            continue

        # Approximation polygon
        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(
            contour,
            0.04 * perimeter,
            True
        )

        vertices = len(approx)

        # Menghitung centroid
        moments = cv2.moments(contour)

        if moments['m00'] == 0:
            continue

        cx = int(moments['m10'] / moments['m00'])
        cy = int(moments['m01'] / moments['m00'])

        # Identifikasi bentuk
        if vertices == 3:
            shape = 'Segitiga'

        elif vertices == 4:

            x, y, w, h = cv2.boundingRect(approx)

            ratio = float(w) / h

            if 0.95 <= ratio <= 1.05:
                shape = 'Persegi'
            else:
                shape = 'Persegi Panjang'

        elif vertices == 10:
            shape = 'Bintang'

        elif vertices > 8:
            shape = 'Lingkaran'

        else:
            shape = 'Bentuk Lain'

        # Menggambar kontur
        cv2.drawContours(
            result,
            [contour],
            -1,
            (255, 0, 0),
            2
        )

        # Menampilkan nama bentuk dan centroid
        cv2.putText(
            result,
            shape,
            (cx - 40, cy - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

        cv2.circle(
            result,
            (cx, cy),
            4,
            (0, 255, 0),
            -1
        )

        shape_data.append({
            'shape': shape,
            'centroid': (cx, cy),
            'vertices': vertices
        })

    return result, binary, shape_data



# ==================================
# I1 - COLOR TRACKING
# ==================================

def color_tracking(
    frame,
    lower_color,
    upper_color,
    additional_ranges=None
):
    """
    Color Tracking menggunakan ruang warna HSV.

    Parameter:
    frame            : Frame kamera BGR.
    lower_color      : Batas bawah HSV utama.
    upper_color      : Batas atas HSV utama.
    additional_ranges: Rentang HSV tambahan (opsional).

    Return:
    hsv    : Citra HSV.
    mask   : Mask hasil deteksi.
    result : Objek yang terdeteksi.
    """

    if frame is None:
        raise ValueError('Frame kamera tidak boleh kosong.')

    frame = np.asarray(frame, dtype=np.uint8)

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            'Frame harus berupa citra BGR 3 channel.'
        )

    # Konversi BGR ke HSV
    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    # Mask rentang warna utama
    lower_color = np.asarray(
        lower_color,
        dtype=np.uint8
    )

    upper_color = np.asarray(
        upper_color,
        dtype=np.uint8
    )

    if lower_color.shape != (3,) or upper_color.shape != (3,):
        raise ValueError(
            'Rentang HSV harus terdiri dari 3 nilai.'
        )

    mask = cv2.inRange(
        hsv,
        lower_color,
        upper_color
    )

    # Menggabungkan rentang HSV tambahan, misalnya warna merah
    if additional_ranges is not None:

        for lower_extra, upper_extra in additional_ranges:

            lower_extra = np.asarray(
                lower_extra,
                dtype=np.uint8
            )

            upper_extra = np.asarray(
                upper_extra,
                dtype=np.uint8
            )

            if (
                lower_extra.shape != (3,)
                or upper_extra.shape != (3,)
            ):
                raise ValueError(
                    'Rentang HSV tambahan harus terdiri dari 3 nilai.'
                )

            extra_mask = cv2.inRange(
                hsv,
                lower_extra,
                upper_extra
            )

            mask = cv2.bitwise_or(
                mask,
                extra_mask
            )

    # Mengambil objek sesuai warna yang terdeteksi
    result = cv2.bitwise_and(
        frame,
        frame,
        mask=mask
    )

    return hsv, mask, result
