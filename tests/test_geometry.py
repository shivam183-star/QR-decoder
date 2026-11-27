"""Unit tests for finder/alignment detection, orientation, and perspective homography."""

import unittest
import cv2
import numpy as np

from qr_decoder.geometry import (
    compute_homography,
    estimate_version,
    find_alignment_pattern,
    find_finder_patterns,
    sample_grid,
)


def _draw_finder(grid: np.ndarray, top: int, left: int) -> None:
    """Draw a 7x7 QR finder pattern onto a binary module grid."""
    for r in range(7):
        for c in range(7):
            if r in (0, 6) or c in (0, 6) or (2 <= r <= 4 and 2 <= c <= 4):
                grid[top + r, left + c] = 1
            else:
                grid[top + r, left + c] = 0


def _draw_alignment(grid: np.ndarray, center_r: int, center_c: int) -> None:
    """Draw a 5x5 QR alignment pattern onto a binary module grid."""
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0):
                grid[center_r + dr, center_c + dc] = 1
            else:
                grid[center_r + dr, center_c + dc] = 0


class TestGeometry(unittest.TestCase):
    def test_homography_round_trip(self) -> None:
        src = [(3.5, 3.5), (21.5, 3.5), (3.5, 21.5), (18.5, 18.5)]
        dst = [(42.0, 50.0), (260.0, 62.0), (30.0, 270.0), (225.0, 240.0)]
        H = compute_homography(src, dst)
        for (u, v), (x_exp, y_exp) in zip(src, dst):
            vec = H @ np.array([u, v, 1.0])
            x, y = vec[0] / vec[2], vec[1] / vec[2]
            self.assertAlmostEqual(x, x_exp, places=6)
            self.assertAlmostEqual(y, y_exp, places=6)

    def test_finder_alignment_and_warped_sampling(self) -> None:
        # Version 2 (25x25) with 4-module quiet zone
        dim = 25
        grid = np.zeros((dim, dim), dtype=np.uint8)
        _draw_finder(grid, 0, 0)
        _draw_finder(grid, 0, dim - 7)
        _draw_finder(grid, dim - 7, 0)
        _draw_alignment(grid, 18, 18)

        # Render scaled 10 px/module with quiet zone
        scale = 10
        padded = np.pad(grid, 4, constant_values=0)
        img = np.kron(padded, np.ones((scale, scale), dtype=np.uint8))

        # Apply slight perspective warp via OpenCV
        h, w = img.shape
        src_q = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst_q = np.float32([[15, 10], [w - 20, 25], [w - 5, h - 10], [25, h - 15]])
        M = cv2.getPerspectiveTransform(src_q, dst_q)
        warped = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_NEAREST)

        tl, tr, bl = find_finder_patterns(warped)
        version = estimate_version(tl, tr, bl)
        self.assertEqual(version, 2)

        align = find_alignment_pattern(warped, tl, tr, bl, version)
        self.assertIsNotNone(align)
        assert align is not None

        src_pts = [(3.5, 3.5), (dim - 3.5, 3.5), (3.5, dim - 3.5), (18.5, 18.5)]
        dst_pts = [(tl.x, tl.y), (tr.x, tr.y), (bl.x, bl.y), align]
        H = compute_homography(src_pts, dst_pts)
        sampled = sample_grid(warped, H, dim)
        self.assertTrue(np.array_equal(sampled, grid))


if __name__ == "__main__":
    unittest.main()
