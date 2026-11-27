"""Unit tests for ISO/IEC 18004 tables, BCH(15,5), BCH(18,6), and GF(2^8) Reed-Solomon."""

import random
import unittest

from qr_decoder.ecc import (
    _bch_encode,
    decode_format_info,
    decode_version_info,
    FORMAT_INFO_MASK,
    FORMAT_POLY,
    VERSION_POLY,
    gf_div,
    gf_inv,
    gf_mul,
    rs_decode,
    rs_encode,
)
from qr_decoder.tables import ALIGNMENT_COORDS, EC_TABLE


def _expected_total_codewords(version: int) -> int:
    """Compute total data+EC codewords for a QR version from module geometry."""
    n = 17 + 4 * version
    total_modules = n * n
    # Subtract 3 finder patterns (8x8 each = 64*3 = 192, including separators)
    # Timing patterns: 2 * (n - 16)
    # Dark module: 1
    # Format info: 31 modules (two 15-bit strips, 1 overlap? Actually 15 + 15 = 30 around finders, plus dark module)
    # Let's compute exact function modules cleanly:
    reserved = 3 * 64  # 3 finders + separators
    reserved += 2 * (n - 16)  # timing patterns
    reserved += 31  # 30 format info modules + 1 dark module
    if version >= 7:
        reserved += 36  # two 6x3 version info blocks
    coords = ALIGNMENT_COORDS[version]
    if coords:
        k = len(coords)
        # k*k alignment patterns of 5x5=25, minus 3 overlapping with finders
        num_align = k * k - 3
        reserved += num_align * 25
        # Alignment patterns on row 6 or col 6 overlap timing patterns (5 modules each)
        # There are (k - 2) such patterns on top row and (k - 2) on left col
        if k > 2:
            reserved -= 2 * (k - 2) * 5
    return (total_modules - reserved) // 8


class TestTablesAndECC(unittest.TestCase):
    def test_ec_table_capacity_invariant(self) -> None:
        for version in range(1, 41):
            expected_cw = _expected_total_codewords(version)
            for level in ("L", "M", "Q", "H"):
                ec_cw, g1_b, g1_d, g2_b, g2_d = EC_TABLE[(version, level)]
                total_cw = g1_b * (g1_d + ec_cw) + g2_b * (g2_d + ec_cw)
                self.assertEqual(
                    total_cw,
                    expected_cw,
                    f"Mismatch at V{version}-{level}: got {total_cw}, expected {expected_cw}",
                )

    def test_bch_format_info_recovery(self) -> None:
        rng = random.Random(42)
        for ec_bits, expected_level in ((0b01, "L"), (0b00, "M"), (0b11, "Q"), (0b10, "H")):
            for mask_id in range(8):
                data = (ec_bits << 3) | mask_id
                codeword = _bch_encode(data, 5, 15, FORMAT_POLY) ^ FORMAT_INFO_MASK
                # 0 to 3 bit flips
                for num_flips in range(4):
                    corrupted = codeword
                    for bit in rng.sample(range(15), num_flips):
                        corrupted ^= 1 << bit
                    level, mask = decode_format_info(corrupted)
                    self.assertEqual((level, mask), (expected_level, mask_id))

    def test_bch_version_info_recovery(self) -> None:
        rng = random.Random(123)
        for version in range(7, 41):
            codeword = _bch_encode(version, 6, 18, VERSION_POLY)
            for num_flips in range(4):
                corrupted = codeword
                for bit in rng.sample(range(18), num_flips):
                    corrupted ^= 1 << bit
                self.assertEqual(decode_version_info(corrupted), version)

    def test_gf_identities(self) -> None:
        for a in range(1, 256):
            inv = gf_inv(a)
            self.assertEqual(gf_mul(a, inv), 1)
            self.assertEqual(gf_div(a, a), 1)
            self.assertEqual(gf_div(1, a), inv)

    def test_reed_solomon_error_correction(self) -> None:
        rng = random.Random(999)
        for data_len, nsym in ((19, 7), (16, 10), (13, 13), (9, 17), (55, 15), (122, 30)):
            data = [rng.randrange(256) for _ in range(data_len)]
            encoded = rs_encode(data, nsym)
            self.assertEqual(rs_decode(encoded, nsym), data)

            max_errors = nsym // 2
            for num_err in (1, max_errors // 2 or 1, max_errors):
                corrupted = list(encoded)
                for pos in rng.sample(range(len(encoded)), num_err):
                    corrupted[pos] ^= rng.randrange(1, 256)
                self.assertEqual(rs_decode(corrupted, nsym), data)

            # Exceeding error capacity should raise ValueError
            too_many = list(encoded)
            for pos in rng.sample(range(len(encoded)), max_errors + 1):
                too_many[pos] ^= rng.randrange(1, 256)
            with self.assertRaises(ValueError):
                rs_decode(too_many, nsym)


if __name__ == "__main__":
    unittest.main()
