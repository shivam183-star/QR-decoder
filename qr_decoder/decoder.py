"""End-to-end QR Code decoding pipeline."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .bitstream import decode_bitstream
from .geometry import (
    FinderPattern,
    compute_homography,
    estimate_version,
    find_alignment_pattern,
    find_finder_patterns,
    sample_grid,
)
from .matrix import (
    deinterleave_and_correct,
    extract_codewords,
    read_format_info,
    read_version_info,
)
from .preprocess import binarize, load_image, to_grayscale
from .tables import ALIGNMENT_COORDS


@dataclass
class QRDecodeResult:
    text: str
    version: int
    ec_level: str
    mask_id: int
    modes: list[str]


def _sample_matrix_for_version(
    binary: np.ndarray,
    tl: FinderPattern,
    tr: FinderPattern,
    bl: FinderPattern,
    version: int,
) -> np.ndarray:
    """Compute homography and sample N x N module matrix for a given version."""
    n = 17 + 4 * version
    src_pts: list[tuple[float, float]] = [
        (3.5, 3.5),
        (n - 3.5, 3.5),
        (3.5, n - 3.5),
    ]
    dst_pts: list[tuple[float, float]] = [
        (tl.x, tl.y),
        (tr.x, tr.y),
        (bl.x, bl.y),
    ]

    align_pt = find_alignment_pattern(binary, tl, tr, bl, version) if version >= 2 else None
    if align_pt is not None:
        a_coord = ALIGNMENT_COORDS[version][-1] + 0.5
        src_pts.append((a_coord, a_coord))
        dst_pts.append(align_pt)
    else:
        src_pts.append((n - 3.5, n - 3.5))
        dst_pts.append((tr.x + bl.x - tl.x, tr.y + bl.y - tl.y))

    H = compute_homography(src_pts, dst_pts)
    return sample_grid(binary, H, n)


def _decode_for_version(
    binary: np.ndarray,
    tl: FinderPattern,
    tr: FinderPattern,
    bl: FinderPattern,
    version: int,
) -> QRDecodeResult:
    matrix = _sample_matrix_for_version(binary, tl, tr, bl, version)

    if version >= 7:
        confirmed_version = read_version_info(matrix)
        if confirmed_version != version:
            version = confirmed_version
            matrix = _sample_matrix_for_version(binary, tl, tr, bl, version)

    ec_level, mask_id = read_format_info(matrix)
    raw_codewords = extract_codewords(matrix, version, mask_id)
    data_bytes = deinterleave_and_correct(raw_codewords, version, ec_level)
    text, modes = decode_bitstream(data_bytes, version)

    return QRDecodeResult(
        text=text,
        version=version,
        ec_level=ec_level,
        mask_id=mask_id,
        modes=modes,
    )


def _decode_binary(binary: np.ndarray) -> QRDecodeResult:
    """Run geometry, ECC, and bitstream decoding on a binarized 0/1 image."""
    tl, tr, bl = find_finder_patterns(binary)
    est_version = estimate_version(tl, tr, bl)
    candidates = [est_version]
    if est_version < 7:
        if est_version > 1:
            candidates.append(est_version - 1)
        if est_version < 6:
            candidates.append(est_version + 1)

    last_err: Exception | None = None
    for ver in candidates:
        try:
            return _decode_for_version(binary, tl, tr, bl, ver)
        except Exception as exc:
            last_err = exc
    raise last_err  # type: ignore[misc]


def decode_array(image: np.ndarray) -> QRDecodeResult:
    """Decode a QR code from a BGR or grayscale NumPy array."""
    gray = to_grayscale(image)
    last_error: Exception | None = None
    for method in ("otsu", "adaptive", "adaptive_fine"):
        try:
            binary = binarize(gray, method=method)
            return _decode_binary(binary)
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Failed to decode QR code: {last_error}") from last_error


def decode_image(path: str | Path) -> QRDecodeResult:
    """Load an image file (PNG/JPG/BMP) with OpenCV and decode its QR code."""
    image = load_image(path)
    return decode_array(image)
