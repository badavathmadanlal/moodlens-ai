import cv2
import numpy as np

EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

def extract_face_features(gray_48: np.ndarray) -> np.ndarray:
    img = cv2.resize(gray_48, (48, 48), interpolation=cv2.INTER_AREA)
    img = cv2.equalizeHist(img).astype(np.float32) / 255.0

    # 1. Sobel gradient magnitudes & orientations (HOG-style 8-bin histograms over 6x6 cells)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.floor((ang % 180.0) / 22.5).astype(np.int32) % 8

    hog_feats = []
    for r in range(0, 48, 8):
        for c in range(0, 48, 8):
            cell_mag = mag[r:r+8, c:c+8]
            cell_bin = bins[r:r+8, c:c+8]
            hist = np.bincount(cell_bin.ravel(), weights=cell_mag.ravel(), minlength=8)
            norm = np.linalg.norm(hist) + 1e-6
            hog_feats.append(hist / norm)

    # 2. Downsampled 12x12 spatial intensity grid (captures brow, eye & mouth geometry)
    spatial = cv2.resize(img, (12, 12), interpolation=cv2.INTER_AREA).ravel()

    # 3. Regional facial zone statistics (forehead/brows, eyes, mouth)
    zones = [img[0:16, :], img[16:30, :], img[30:48, :]]
    zone_stats = np.array([[z.mean(), z.std()] for z in zones], dtype=np.float32).ravel()

    return np.concatenate([np.concatenate(hog_feats), spatial, zone_stats]).astype(np.float32)
