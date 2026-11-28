"""Image loading, grayscale conversion, and binarization via OpenCV."""

from pathlib import Path
import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as a BGR uint8 NumPy array."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Image file not found: {resolved}")
    image = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to decode image file: {resolved}")
    if image.ndim == 3 and image.shape[2] == 4:
        # Composite alpha channel onto white background so transparent QR PNGs decode cleanly.
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        composited = bgr * alpha + 255.0 * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale image to single-channel uint8 grayscale."""
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def binarize(gray: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """Binarize a grayscale image into 0 (light/white) and 1 (dark/black) uint8 modules.

    Args:
        gray: 2D uint8 grayscale image.
        method: 'adaptive' (Gaussian local threshold, robust to uneven lighting)
                or 'otsu' (global Otsu threshold, ideal for clean bimodal scans).
    """
    gray_u8 = to_grayscale(gray)
    if method == "otsu":
        _, binary = cv2.threshold(gray_u8, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return binary.astype(np.uint8)
    if method == "adaptive":
        min_dim = min(gray_u8.shape[:2])
        block_size = max(31, (min_dim // 4) | 1)
        if block_size % 2 == 0:
            block_size += 1
        binary = cv2.adaptiveThreshold(
            gray_u8,
            1,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            5,
        )
        return binary.astype(np.uint8)
    if method == "adaptive_fine":
        blurred = cv2.GaussianBlur(gray_u8, (3, 3), 0)
        min_dim = min(gray_u8.shape[:2])
        block_size = max(15, (min_dim // 10) | 1)
        if block_size % 2 == 0:
            block_size += 1
        binary = cv2.adaptiveThreshold(
            blurred,
            1,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            3,
        )
        return binary.astype(np.uint8)
    raise ValueError(f"Unknown binarization method: {method}")
