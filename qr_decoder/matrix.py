"""QR matrix metadata extraction, unmasking, zig-zag reading, and block de-interleaving."""

from itertools import product
import numpy as np

from .ecc import (
    decode_format_info_with_distance,
    decode_version_info,
    rs_decode,
)
from .tables import ALIGNMENT_COORDS, EC_TABLE


MASK_FUNCTIONS = (
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
)


def read_format_info(matrix: np.ndarray) -> tuple[str, int]:
    """Read and BCH-decode format information -> (ec_level, mask_id)."""
    n = matrix.shape[0]
    primary_coords = (
        [(8, c) for c in range(6)]
        + [(8, 7), (8, 8), (7, 8)]
        + [(r, 8) for r in range(5, -1, -1)]
    )
    raw1 = 0
    for r, c in primary_coords:
        raw1 = (raw1 << 1) | int(matrix[r, c])

    backup_coords = [(r, 8) for r in range(n - 1, n - 8, -1)] + [
        (8, c) for c in range(n - 8, n)
    ]
    raw2 = 0
    for r, c in backup_coords:
        raw2 = (raw2 << 1) | int(matrix[r, c])

    candidates: list[tuple[int, str, int]] = []
    for raw in (raw1, raw2):
        try:
            level, mask_id, dist = decode_format_info_with_distance(raw)
            candidates.append((dist, level, mask_id))
        except ValueError:
            pass

    if not candidates:
        raise ValueError("Unrecoverable format info in both primary and backup strips")

    candidates.sort(key=lambda item: item[0])
    _, best_level, best_mask = candidates[0]
    return best_level, best_mask


def read_version_info(matrix: np.ndarray) -> int:
    """Read and BCH-decode 18-bit version info for Version >= 7."""
    n = matrix.shape[0]
    # Block 1: above Bottom-Left finder (LSB first)
    raw1 = 0
    bit_idx = 0
    for c in range(6):
        for r in range(n - 11, n - 8):
            raw1 |= int(matrix[r, c]) << bit_idx
            bit_idx += 1
    try:
        return decode_version_info(raw1)
    except ValueError:
        pass

    # Block 2: left of Top-Right finder (LSB first)
    raw2 = 0
    bit_idx = 0
    for r in range(6):
        for c in range(n - 11, n - 8):
            raw2 |= int(matrix[r, c]) << bit_idx
            bit_idx += 1
    return decode_version_info(raw2)


def build_function_mask(version: int) -> np.ndarray:
    """Return boolean N x N mask where True marks non-data function modules."""
    n = 17 + 4 * version
    mask = np.zeros((n, n), dtype=bool)

    # Three 8x8 finder+separator zones + format info strips + dark module
    mask[0:9, 0:9] = True
    mask[0:9, n - 8 : n] = True
    mask[n - 8 : n, 0:9] = True

    # Timing patterns (row 6 and column 6)
    mask[6, :] = True
    mask[:, 6] = True

    # Alignment patterns
    coords = ALIGNMENT_COORDS[version]
    for r, c in product(coords, coords):
        if (r < 9 and c < 9) or (r < 9 and c >= n - 8) or (r >= n - 8 and c < 9):
            continue
        mask[r - 2 : r + 3, c - 2 : c + 3] = True

    # Version information blocks (Version >= 7)
    if version >= 7:
        mask[n - 11 : n - 8, 0:6] = True
        mask[0:6, n - 11 : n - 8] = True

    return mask


def extract_codewords(matrix: np.ndarray, version: int, mask_id: int) -> list[int]:
    """Unmask data modules and read 8-bit codewords in standard 2-column zig-zag."""
    n = 17 + 4 * version
    func_mask = build_function_mask(version)
    mask_fn = MASK_FUNCTIONS[mask_id]

    codewords: list[int] = []
    cur_byte = 0
    bit_count = 0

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
                    bit = int(matrix[row, c]) ^ (1 if mask_fn(row, c) else 0)
                    cur_byte = (cur_byte << 1) | bit
                    bit_count += 1
                    if bit_count == 8:
                        codewords.append(cur_byte)
                        cur_byte = 0
                        bit_count = 0
        col -= 2
        upward = not upward

    return codewords


def deinterleave_and_correct(
    raw_codewords: list[int], version: int, ec_level: str
) -> bytes:
    """De-interleave data/EC blocks and apply Reed-Solomon error correction."""
    ec_cw, g1_b, g1_d, g2_b, g2_d = EC_TABLE[(version, ec_level)]
    total_blocks = g1_b + g2_b
    expected_len = g1_b * (g1_d + ec_cw) + g2_b * (g2_d + ec_cw)
    if len(raw_codewords) < expected_len:
        raise ValueError(
            f"Insufficient codewords: got {len(raw_codewords)}, expected {expected_len}"
        )

    blocks_data: list[list[int]] = [
        [0] * (g1_d if b < g1_b else g2_d) for b in range(total_blocks)
    ]
    blocks_ec: list[list[int]] = [[0] * ec_cw for _ in range(total_blocks)]

    idx = 0
    # Interleaved data codewords
    for i in range(g1_d):
        for b in range(total_blocks):
            blocks_data[b][i] = raw_codewords[idx]
            idx += 1
    if g2_b > 0:
        for b in range(g1_b, total_blocks):
            blocks_data[b][g1_d] = raw_codewords[idx]
            idx += 1

    # Interleaved EC codewords
    for i in range(ec_cw):
        for b in range(total_blocks):
            blocks_ec[b][i] = raw_codewords[idx]
            idx += 1

    # Reed-Solomon decode each block
    corrected_bytes = bytearray()
    for b in range(total_blocks):
        corrected = rs_decode(blocks_data[b] + blocks_ec[b], ec_cw)
        corrected_bytes.extend(corrected)

    return bytes(corrected_bytes)
