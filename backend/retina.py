"""Pemeriksaan kasar: apakah sebuah foto tampak seperti foto retina (fundus)?

Bukan penilaian mutu atau diagnosis. Gunanya menangkap salah unggah yang jelas, misalnya foto wajah atau foto mata dari
ponsel. Warna saja tidak cukup (kulit dan jeruk juga oranye, sebagian foto retina kehijauan), jadi yang utama adalah
bentuknya: bidang terang membulat, sudut foto gelap, dan permukaan halus. Batasnya dipilih dari foto DDR, foto retina
kamera lain, dan foto sehari-hari; foto retina yang dipotong sampai tepi gelapnya hilang kadang tidak dikenali.
"""
from io import BytesIO

from PIL import Image

SIDE = 384


def looks_like_retina(content: bytes) -> bool:
    """`content` harus sudah lolos cases.clean_image."""
    import cv2  # impor lambat: hanya dibutuhkan saat ada unggahan
    import numpy as np

    with Image.open(BytesIO(content)) as image:
        image.draft("RGB", (SIDE * 2, SIDE * 2))
        image = image.convert("RGB")
        image.thumbnail((SIDE, SIDE), Image.Resampling.BOX)
        rgb = np.asarray(image)
    red, green, blue = (rgb[..., channel].astype(np.float32) for channel in range(3))

    # Bidang terang terbesar.
    mask = (cv2.GaussianBlur(red, (5, 5), 0) > 20).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return False
    mask = (labels == 1 + stats[1:, 4].argmax()).astype(np.uint8)
    core = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=12, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if core.sum() < 500:
        return False

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (cx, cy), radius = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
    height, width = mask.shape
    ys, xs = np.mgrid[:height, :width]
    roundness = mask[(xs - cx) ** 2 + (ys - cy) ** 2 <= radius ** 2].mean()
    size = max(6, int(0.07 * min(height, width)))
    corners = np.mean([mask[rows, cols].mean() for rows in (slice(size), slice(-size, None))
                       for cols in (slice(size), slice(-size, None))])

    r, g, b = red[core].mean(), green[core].mean(), blue[core].mean()
    red_over_blue, red_over_green = (r - b) / (r + 1), (r - g) / (r + 1)
    texture = (green / (cv2.GaussianBlur(green, (0, 0), 15) + 1))[core].std()
    if corners <= 0.05:
        # Bidang yang kurang bulat (foto gepeng atau terpotong) harus lebih halus, supaya foto mata luar tidak lolos.
        return bool(red_over_blue >= 0.05 and (roundness >= 0.85 and texture <= 0.22 or roundness >= 0.65 and texture <= 0.18))
    # Tanpa sudut gelap (foto dipotong rapat): warnanya harus merah-oranye yang seragam.
    hue_spread = np.arctan2(green[core] - blue[core], red[core] - green[core] + 1e-3).std()
    ordered = ((red > green) & (green >= blue - 6))[core].mean()
    return bool(red_over_blue >= 0.5 and red_over_green >= 0.3 and texture <= 0.16 and hue_spread <= 0.3 and ordered >= 0.97)
