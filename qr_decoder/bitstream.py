"""QR data bitstream parser (Numeric, Alphanumeric, Byte, Kanji, ECI)."""

from .tables import ALPHANUMERIC_CHARS

MODE_TERMINATOR = 0b0000
MODE_NUMERIC = 0b0001
MODE_ALPHANUMERIC = 0b0010
MODE_STRUCTURED_APPEND = 0b0011
MODE_BYTE = 0b0100
MODE_FNC1_FIRST = 0b0101
MODE_ECI = 0b0111
MODE_KANJI = 0b1000
MODE_FNC1_SECOND = 0b1001

# Character count indicator bit widths by (mode, version_tier)
# Tiers: 0 = V1-9, 1 = V10-26, 2 = V27-40
_CHAR_COUNT_BITS = {
    MODE_NUMERIC: (10, 12, 14),
    MODE_ALPHANUMERIC: (9, 11, 13),
    MODE_BYTE: (8, 16, 16),
    MODE_KANJI: (8, 10, 12),
}


class BitReader:
    """MSB-first bit stream reader over a byte buffer."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._byte_pos = 0
        self._bit_pos = 0  # bits consumed in current byte (0..7)

    def bits_remaining(self) -> int:
        return (len(self._data) - self._byte_pos) * 8 - self._bit_pos

    def read_bits(self, num_bits: int) -> int:
        if num_bits < 0 or num_bits > self.bits_remaining():
            raise ValueError(
                f"Cannot read {num_bits} bits (remaining: {self.bits_remaining()})"
            )
        result = 0
        while num_bits > 0:
            avail = 8 - self._bit_pos
            take = min(num_bits, avail)
            shift = avail - take
            mask = (1 << take) - 1
            bits = (self._data[self._byte_pos] >> shift) & mask
            result = (result << take) | bits
            num_bits -= take
            self._bit_pos += take
            if self._bit_pos == 8:
                self._bit_pos = 0
                self._byte_pos += 1
        return result


def _version_tier(version: int) -> int:
    if version <= 9:
        return 0
    if version <= 26:
        return 1
    return 2


def decode_bitstream(data: bytes, version: int) -> tuple[str, list[str]]:
    """Decode corrected data codewords into (text, modes_used)."""
    reader = BitReader(data)
    tier = _version_tier(version)
    output: list[str] = []
    modes_used: list[str] = []

    while reader.bits_remaining() >= 4:
        mode = reader.read_bits(4)
        if mode == MODE_TERMINATOR:
            break

        if mode == MODE_ECI:
            first = reader.read_bits(8)
            if (first & 0x80) == 0:
                pass
            elif (first & 0xC0) == 0x80:
                reader.read_bits(8)
            elif (first & 0xE0) == 0xC0:
                reader.read_bits(16)
            modes_used.append("ECI")
            continue

        if mode in (MODE_FNC1_FIRST, MODE_FNC1_SECOND):
            if mode == MODE_FNC1_SECOND:
                reader.read_bits(8)
            modes_used.append("FNC1")
            continue

        if mode == MODE_STRUCTURED_APPEND:
            reader.read_bits(16)
            modes_used.append("STRUCTURED_APPEND")
            continue

        if mode not in _CHAR_COUNT_BITS:
            raise ValueError(f"Unsupported QR mode indicator: {mode:#06b}")

        count_bits = _CHAR_COUNT_BITS[mode][tier]
        count = reader.read_bits(count_bits)

        if mode == MODE_NUMERIC:
            modes_used.append("NUMERIC")
            while count >= 3:
                val = reader.read_bits(10)
                if val >= 1000:
                    raise ValueError(f"Invalid 3-digit numeric value: {val}")
                output.append(f"{val:03d}")
                count -= 3
            if count == 2:
                val = reader.read_bits(7)
                if val >= 100:
                    raise ValueError(f"Invalid 2-digit numeric value: {val}")
                output.append(f"{val:02d}")
            elif count == 1:
                val = reader.read_bits(4)
                if val >= 10:
                    raise ValueError(f"Invalid 1-digit numeric value: {val}")
                output.append(f"{val:d}")

        elif mode == MODE_ALPHANUMERIC:
            modes_used.append("ALPHANUMERIC")
            while count >= 2:
                val = reader.read_bits(11)
                output.append(ALPHANUMERIC_CHARS[val // 45])
                output.append(ALPHANUMERIC_CHARS[val % 45])
                count -= 2
            if count == 1:
                val = reader.read_bits(6)
                output.append(ALPHANUMERIC_CHARS[val])

        elif mode == MODE_BYTE:
            modes_used.append("BYTE")
            raw = bytes(reader.read_bits(8) for _ in range(count))
            try:
                output.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                output.append(raw.decode("latin-1"))

        elif mode == MODE_KANJI:
            modes_used.append("KANJI")
            raw_kanji = bytearray()
            for _ in range(count):
                val = reader.read_bits(13)
                assembled = ((val // 0xC0) << 8) | (val % 0xC0)
                assembled += 0x8140 if assembled < 0x1F00 else 0xC140
                raw_kanji.extend([(assembled >> 8) & 0xFF, assembled & 0xFF])
            output.append(raw_kanji.decode("shift_jis"))

    return "".join(output), modes_used
