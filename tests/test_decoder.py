"""End-to-end tests for QR Code PNG decoding across modes, versions, and distortions."""

from itertools import product
from pathlib import Path
import unittest
import cv2
import numpy as np

from qr_decoder import decode_array, decode_image
from qr_decoder.ecc import (
    FORMAT_INFO_MASK,
    FORMAT_POLY,
    VERSION_POLY,
    _bch_encode,
    rs_encode,
)
from qr_decoder.matrix import MASK_FUNCTIONS, build_function_mask
from qr_decoder.tables import ALIGNMENT_COORDS, ALPHANUMERIC_CHARS, EC_TABLE

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
_EC_BITS = {"L": 0b01, "M": 0b00, "Q": 0b11, "H": 0b10}


def _encode_qr_matrix(
    text: str, mode: str, version: int, ec_level: str, mask_id: int
) -> np.ndarray:
    """Minimal ISO/IEC 18004 encoder used solely to synthesize verified test PNGs."""
    ec_cw, g1_b, g1_d, g2_b, g2_d = EC_TABLE[(version, ec_level)]
    total_data_cw = g1_b * g1_d + g2_b * g2_d

    bits: list[int] = []

    def push(val: int, width: int) -> None:
        for i in range(width - 1, -1, -1):
            bits.append((val >> i) & 1)

    tier = 0 if version <= 9 else (1 if version <= 26 else 2)
    if mode == "BYTE":
        raw = text.encode("utf-8")
        push(0b0100, 4)
        push(len(raw), (8, 16, 16)[tier])
        for b in raw:
            push(b, 8)
    elif mode == "NUMERIC":
        push(0b0001, 4)
        push(len(text), (10, 12, 14)[tier])
        i = 0
        while i + 3 <= len(text):
            push(int(text[i : i + 3]), 10)
            i += 3
        if len(text) - i == 2:
            push(int(text[i : i + 2]), 7)
        elif len(text) - i == 1:
            push(int(text[i]), 4)
    elif mode == "ALPHANUMERIC":
        push(0b0010, 4)
        push(len(text), (9, 11, 13)[tier])
        i = 0
        while i + 2 <= len(text):
            v = ALPHANUMERIC_CHARS.index(text[i]) * 45 + ALPHANUMERIC_CHARS.index(text[i + 1])
            push(v, 11)
            i += 2
        if i < len(text):
            push(ALPHANUMERIC_CHARS.index(text[i]), 6)
    else:
        raise ValueError(f"Unsupported test mode: {mode}")

    cap_bits = total_data_cw * 8
    term = min(4, cap_bits - len(bits))
    push(0, term)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_cw = [
        int("".join(str(b) for b in bits[i : i + 8]), 2)
        for i in range(0, len(bits), 8)
    ]
    pad_bytes = (0xEC, 0x11)
    idx = 0
    while len(data_cw) < total_data_cw:
        data_cw.append(pad_bytes[idx % 2])
        idx += 1

    # Split into blocks and RS encode
    blocks_d: list[list[int]] = []
    blocks_ec: list[list[int]] = []
    pos = 0
    for b in range(g1_b + g2_b):
        d_len = g1_d if b < g1_b else g2_d
        blk = data_cw[pos : pos + d_len]
        pos += d_len
        encoded = rs_encode(blk, ec_cw)
        blocks_d.append(encoded[:d_len])
        blocks_ec.append(encoded[d_len:])

    # Interleave
    interleaved: list[int] = []
    for i in range(g1_d):
        for blk in blocks_d:
            interleaved.append(blk[i])
    if g2_b > 0:
        for b in range(g1_b, g1_b + g2_b):
            interleaved.append(blocks_d[b][g1_d])
    for i in range(ec_cw):
        for blk in blocks_ec:
            interleaved.append(blk[i])

    # Place into N x N matrix
    n = 17 + 4 * version
    mat = np.zeros((n, n), dtype=np.uint8)
    func_mask = build_function_mask(version)

    # Finders
    for top, left in ((0, 0), (0, n - 7), (n - 7, 0)):
        for r in range(7):
            for c in range(7):
                if r in (0, 6) or c in (0, 6) or (2 <= r <= 4 and 2 <= c <= 4):
                    mat[top + r, left + c] = 1

    # Timing
    for i in range(8, n - 8):
        v = 1 if i % 2 == 0 else 0
        mat[6, i] = v
        mat[i, 6] = v

    # Dark module
    mat[4 * version + 9, 8] = 1

    # Alignment
    for r, c in product(ALIGNMENT_COORDS[version], ALIGNMENT_COORDS[version]):
        if (r < 9 and c < 9) or (r < 9 and c >= n - 8) or (r >= n - 8 and c < 9):
            continue
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0):
                    mat[r + dr, c + dc] = 1

    # Format info
    fmt = _bch_encode((_EC_BITS[ec_level] << 3) | mask_id, 5, 15, FORMAT_POLY) ^ FORMAT_INFO_MASK
    primary = (
        [(8, c) for c in range(6)]
        + [(8, 7), (8, 8), (7, 8)]
        + [(r, 8) for r in range(5, -1, -1)]
    )
    backup = [(r, 8) for r in range(n - 1, n - 8, -1)] + [(8, c) for c in range(n - 8, n)]
    for i, (r, c) in enumerate(primary):
        mat[r, c] = (fmt >> (14 - i)) & 1
    for i, (r, c) in enumerate(backup):
        mat[r, c] = (fmt >> (14 - i)) & 1

    # Version info
    if version >= 7:
        ver_bits = _bch_encode(version, 6, 18, VERSION_POLY)
        bit_idx = 0
        for c in range(6):
            for r in range(n - 11, n - 8):
                b = (ver_bits >> bit_idx) & 1
                mat[r, c] = b
                mat[c, r] = b
                bit_idx += 1

    # Zig-zag data placement
    mask_fn = MASK_FUNCTIONS[mask_id]
    bit_stream = [(cw >> b) & 1 for cw in interleaved for b in range(7, -1, -1)]
    b_idx = 0
    col = n - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        row_range = range(n - 1, -1, -1) if upward else range(n)
        for row in row_range:
            for dc in (0, -1):
                c = col + dc
                if not func_mask[row, c]:
                    bit = bit_stream[b_idx] if b_idx < len(bit_stream) else 0
                    b_idx += 1
                    mat[row, c] = bit ^ (1 if mask_fn(row, c) else 0)
        col -= 2
        upward = not upward

    return mat


def _render_png(mat: np.ndarray, path: Path, scale: int = 10, quiet: int = 4) -> np.ndarray:
    padded = np.pad(mat, quiet, constant_values=0)
    img = np.kron(padded, np.ones((scale, scale), dtype=np.uint8))
    gray = ((1 - img) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), gray)
    return gray


class TestEndToEndDecoder(unittest.TestCase):
    def test_hello_world_byte_png(self) -> None:
        mat = _encode_qr_matrix("Hello, QR World!", "BYTE", version=1, ec_level="L", mask_id=2)
        png_path = SAMPLES_DIR / "hello_world.png"
        _render_png(mat, png_path)

        res = decode_image(png_path)
        self.assertEqual(res.text, "Hello, QR World!")
        self.assertEqual((res.version, res.ec_level, res.mask_id), (1, "L", 2))
        self.assertEqual(res.modes, ["BYTE"])

    def test_numeric_v1_png(self) -> None:
        mat = _encode_qr_matrix("0123456789012345", "NUMERIC", version=1, ec_level="H", mask_id=5)
        png_path = SAMPLES_DIR / "numeric_v1.png"
        _render_png(mat, png_path)

        res = decode_image(png_path)
        self.assertEqual(res.text, "0123456789012345")
        self.assertEqual((res.version, res.ec_level, res.mask_id), (1, "H", 5))
        self.assertEqual(res.modes, ["NUMERIC"])

    def test_alphanumeric_v2_perspective_warped_and_shaded(self) -> None:
        payload = "HTTP://EXAMPLE.COM/QR-TEST"
        mat = _encode_qr_matrix(payload, "ALPHANUMERIC", version=2, ec_level="Q", mask_id=7)
        gray = _render_png(mat, SAMPLES_DIR / "alnum_v2_clean.png", scale=12)

        # Apply perspective warp + uneven lighting gradient
        h, w = gray.shape
        src_q = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst_q = np.float32([[20, 12], [w - 28, 30], [w - 8, h - 14], [32, h - 22]])
        M = cv2.getPerspectiveTransform(src_q, dst_q)
        warped = cv2.warpPerspective(gray, M, (w, h), borderValue=255)
        # Add diagonal illumination gradient
        grad = np.linspace(0.55, 1.0, w, dtype=np.float32)[None, :]
        shaded = np.clip(warped.astype(np.float32) * grad, 0, 255).astype(np.uint8)
        warped_path = SAMPLES_DIR / "alnum_v2_warped.png"
        cv2.imwrite(str(warped_path), shaded)

        res = decode_image(warped_path)
        self.assertEqual(res.text, payload)
        self.assertEqual((res.version, res.ec_level, res.mask_id), (2, "Q", 7))
        self.assertEqual(res.modes, ["ALPHANUMERIC"])

    def test_version_7_with_version_info_and_multiblock_rs(self) -> None:
        payload = "ISO/IEC 18004 Version 7 multi-block Reed-Solomon test with UTF-8: ✓"
        mat = _encode_qr_matrix(payload, "BYTE", version=7, ec_level="Q", mask_id=3)
        padded = np.pad(mat, 4, constant_values=0)
        img = np.kron(padded, np.ones((8, 8), dtype=np.uint8))
        gray = ((1 - img) * 255).astype(np.uint8)

        res = decode_array(gray)
        self.assertEqual(res.text, payload)
        self.assertEqual((res.version, res.ec_level, res.mask_id), (7, "Q", 3))


if __name__ == "__main__":
    unittest.main()
