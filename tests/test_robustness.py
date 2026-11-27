"""Robustness tests: sizes, orientations (90/180/270/45 deg), and occlusion/error correction."""

import unittest
import cv2
import numpy as np

from qr_decoder import decode_array
from tests.test_decoder import _encode_qr_matrix


def _render_gray(mat: np.ndarray, scale: int, quiet: int = 4) -> np.ndarray:
    padded = np.pad(mat, quiet, constant_values=0)
    img = np.kron(padded, np.ones((scale, scale), dtype=np.uint8))
    return ((1 - img) * 255).astype(np.uint8)


def _rotate_image(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape
    diag = int(np.ceil(np.hypot(w, h))) + 40
    canvas = np.full((diag, diag), 255, dtype=np.uint8)
    y0 = (diag - h) // 2
    x0 = (diag - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = gray
    M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(canvas, M, (diag, diag), borderValue=255)


class TestRobustness(unittest.TestCase):
    def test_different_sizes(self) -> None:
        mat = _encode_qr_matrix("SIZE-TEST-123", "ALPHANUMERIC", version=1, ec_level="M", mask_id=1)
        for scale in (3, 5, 10, 20):
            with self.subTest(scale=scale):
                res = decode_array(_render_gray(mat, scale=scale))
                self.assertEqual(res.text, "SIZE-TEST-123")

    def test_cardinal_rotations(self) -> None:
        mat = _encode_qr_matrix("ROTATE-90-180-270", "ALPHANUMERIC", version=2, ec_level="M", mask_id=4)
        gray = _render_gray(mat, scale=10)
        for k in (1, 2, 3):  # 90, 180, 270 deg
            with self.subTest(rot_90_steps=k):
                rotated = np.rot90(gray, k=k)
                res = decode_array(rotated)
                self.assertEqual(res.text, "ROTATE-90-180-270")

    def test_diagonal_45_degree_rotation(self) -> None:
        mat = _encode_qr_matrix("DIAGONAL-45", "ALPHANUMERIC", version=2, ec_level="M", mask_id=3)
        gray = _render_gray(mat, scale=10)
        rotated = _rotate_image(gray, 45.0)
        res = decode_array(rotated)
        self.assertEqual(res.text, "DIAGONAL-45")

    def test_small_portion_missing_data_ec_recovery(self) -> None:
        # Version 2-H can correct up to 14 corrupted byte codewords (28 EC bytes)
        payload = "ERROR-CORRECTION-OK"
        mat = _encode_qr_matrix(payload, "ALPHANUMERIC", version=2, ec_level="H", mask_id=6)
        gray = _render_gray(mat, scale=10)
        # Blank out a 25x25 px square in the bottom-right data region (away from finders)
        occluded = gray.copy()
        occluded[200:225, 200:225] = 255
        res = decode_array(occluded)
        self.assertEqual(res.text, payload)

    def test_missing_primary_format_strip_uses_backup(self) -> None:
        payload = "BACKUP-OK"
        mat = _encode_qr_matrix(payload, "ALPHANUMERIC", version=1, ec_level="H", mask_id=0)
        gray = _render_gray(mat, scale=10)
        # Wipe out primary format strip at row 8, cols 0..8 (with quiet=4, row 12, cols 4..13)
        occluded = gray.copy()
        occluded[120:130, 40:130] = 255
        res = decode_array(occluded)
        self.assertEqual(res.text, payload)


if __name__ == "__main__":
    unittest.main()
