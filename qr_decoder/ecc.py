"""BCH(15,5), BCH(18,6) and GF(2^8) Reed-Solomon error-correcting decoders."""

from .tables import FORMAT_EC_LEVELS

# ---------------------------------------------------------------------------
# BCH(15,5) for 15-bit Format Information and BCH(18,6) for 18-bit Version Info
# ---------------------------------------------------------------------------

FORMAT_INFO_MASK = 0x5412
FORMAT_POLY = 0x537    # x^10 + x^8 + x^5 + x^4 + x^2 + x + 1
VERSION_POLY = 0x1F25  # x^12 + x^11 + x^10 + x^9 + x^8 + x^5 + x^2 + 1


def _bch_encode(data: int, data_bits: int, total_bits: int, poly: int) -> int:
    """Compute systematic BCH codeword by polynomial long division in GF(2)."""
    ecc_bits = total_bits - data_bits
    rem = data << ecc_bits
    for bit in range(total_bits - 1, ecc_bits - 1, -1):
        if (rem >> bit) & 1:
            rem ^= poly << (bit - ecc_bits)
    return (data << ecc_bits) | rem


_VALID_FORMAT_CODEWORDS: list[tuple[int, int]] = [
    (d, _bch_encode(d, 5, 15, FORMAT_POLY)) for d in range(32)
]

_VALID_VERSION_CODEWORDS: list[tuple[int, int]] = [
    (v, _bch_encode(v, 6, 18, VERSION_POLY)) for v in range(7, 41)
]


def decode_format_info_with_distance(raw_bits: int) -> tuple[str, int, int]:
    """Decode 15-bit format information -> (ec_level, mask_id, hamming_distance)."""
    unmasked = raw_bits ^ FORMAT_INFO_MASK
    best_data = -1
    best_dist = 16
    for data, codeword in _VALID_FORMAT_CODEWORDS:
        dist = (unmasked ^ codeword).bit_count()
        if dist < best_dist:
            best_dist = dist
            best_data = data
            if dist == 0:
                break
    if best_dist > 3 or best_data < 0:
        raise ValueError(f"Unrecoverable format info (min Hamming distance={best_dist})")
    ec_bits = (best_data >> 3) & 0x03
    mask_id = best_data & 0x07
    return FORMAT_EC_LEVELS[ec_bits], mask_id, best_dist


def decode_format_info(raw_bits: int) -> tuple[str, int]:
    """Decode 15-bit format information (unmasked with 0x5412) -> (ec_level, mask_id).

    Corrects up to 3 bit errors via minimum Hamming distance over all 32 valid
    BCH(15,5) codewords.
    """
    level, mask_id, _ = decode_format_info_with_distance(raw_bits)
    return level, mask_id


def decode_version_info(raw_bits: int) -> int:
    """Decode 18-bit version information (Versions 7-40) -> version number.

    Corrects up to 3 bit errors via minimum Hamming distance over all 34 valid
    BCH(18,6) codewords.
    """
    best_version = -1
    best_dist = 19
    for version, codeword in _VALID_VERSION_CODEWORDS:
        dist = (raw_bits ^ codeword).bit_count()
        if dist < best_dist:
            best_dist = dist
            best_version = version
            if dist == 0:
                break
    if best_dist > 3 or best_version < 7:
        raise ValueError(f"Unrecoverable version info (min Hamming distance={best_dist})")
    return best_version


# ---------------------------------------------------------------------------
# GF(2^8) Arithmetic with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
# ---------------------------------------------------------------------------

GF_EXP = [0] * 512
GF_LOG = [0] * 256

_x = 1
for _i in range(255):
    GF_EXP[_i] = _x
    GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    GF_EXP[_i] = GF_EXP[_i - 255]


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GF_EXP[GF_LOG[a] + GF_LOG[b]]


def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("Division by zero in GF(2^8)")
    if a == 0:
        return 0
    return GF_EXP[(GF_LOG[a] - GF_LOG[b]) % 255]


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("Inverse of zero in GF(2^8)")
    return GF_EXP[255 - GF_LOG[a]]


def gf_poly_eval(poly: list[int], x: int) -> int:
    """Evaluate polynomial (highest-degree coefficient first) at x."""
    y = poly[0]
    for coeff in poly[1:]:
        y = gf_mul(y, x) ^ coeff
    return y


def gf_poly_mul(p: list[int], q: list[int]) -> list[int]:
    """Multiply two polynomials in GF(2^8) (highest-degree first)."""
    res = [0] * (len(p) + len(q) - 1)
    for i, ci in enumerate(p):
        if ci == 0:
            continue
        for j, cj in enumerate(q):
            res[i + j] ^= gf_mul(ci, cj)
    return res


def rs_generator_poly(nsym: int) -> list[int]:
    """Build Reed-Solomon generator polynomial g(x) = prod_{i=0}^{nsym-1} (x - alpha^i)."""
    g = [1]
    for i in range(nsym):
        g = gf_poly_mul(g, [1, GF_EXP[i]])
    return g


def rs_encode(data: list[int], nsym: int) -> list[int]:
    """Encode data codewords with nsym Reed-Solomon EC codewords (useful for testing)."""
    gen = rs_generator_poly(nsym)
    padded = list(data) + [0] * nsym
    for i in range(len(data)):
        coef = padded[i]
        if coef != 0:
            for j in range(1, len(gen)):
                padded[i + j] ^= gf_mul(gen[j], coef)
    return list(data) + padded[len(data):]


def rs_decode(codewords: list[int], nsym: int) -> list[int]:
    """Correct errors in a Reed-Solomon codeword block and return data codewords.

    Implements:
      1. Syndrome computation S_0 ... S_{nsym-1}
      2. Berlekamp-Massey algorithm for error locator polynomial Lambda(x)
      3. Chien search for error positions
      4. Forney's algorithm for error magnitudes
    """
    n = len(codewords)
    if n > 255:
        raise ValueError(f"RS block length {n} exceeds GF(2^8) limit 255")
    if nsym <= 0 or n <= nsym:
        raise ValueError("Invalid nsym for RS block")

    # 1. Compute syndromes: S_i = R(alpha^i)
    synd = [gf_poly_eval(codewords, GF_EXP[i]) for i in range(nsym)]
    if max(synd) == 0:
        return list(codewords[:-nsym])

    # 2. Berlekamp-Massey (low-degree-first representation for Lambda)
    err_loc = [1]
    old_loc = [1]
    for i in range(nsym):
        delta = synd[i]
        for j in range(1, len(err_loc)):
            delta ^= gf_mul(err_loc[j], synd[i - j])
        old_loc.insert(0, 0)
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [gf_mul(c, delta) for c in old_loc]
                old_loc = [gf_mul(c, gf_inv(delta)) for c in err_loc]
                err_loc = new_loc
            for j in range(len(old_loc)):
                err_loc[j] ^= gf_mul(delta, old_loc[j])

    num_errors = len(err_loc) - 1
    if num_errors * 2 > nsym:
        raise ValueError(f"Too many errors to correct ({num_errors} > {nsym // 2})")

    # 3. Chien search: find roots of Lambda(x) among alpha^{-pos}
    # Reverse err_loc to highest-degree-first for gf_poly_eval
    err_loc_rev = err_loc[::-1]
    err_pos: list[int] = []
    for pos in range(n):
        # X_k = alpha^(n - 1 - pos), so X_k^{-1} = alpha^(255 - (n - 1 - pos))
        power = (n - 1 - pos) % 255
        inv_x = GF_EXP[(255 - power) % 255]
        if gf_poly_eval(err_loc_rev, inv_x) == 0:
            err_pos.append(pos)

    if len(err_pos) != num_errors:
        raise ValueError("Chien search failed to locate all error positions")

    # 4. Forney's algorithm
    # Omega(x) = (S(x) * Lambda(x)) mod x^nsym  (where S(x) = sum S_i x^i)
    # In low-degree-first:
    omega_low = [0] * nsym
    for i in range(nsym):
        s_i = synd[i]
        if s_i == 0:
            continue
        for j in range(len(err_loc)):
            if i + j < nsym:
                omega_low[i + j] ^= gf_mul(s_i, err_loc[j])

    # Formal derivative Lambda'(x) in GF(2^8): odd-indexed coefficients
    err_loc_prime_low = [err_loc[j] if j % 2 == 1 else 0 for j in range(1, len(err_loc))]
    omega_high = omega_low[::-1]
    prime_high = err_loc_prime_low[::-1] if err_loc_prime_low else [0]

    corrected = list(codewords)
    for pos in err_pos:
        power = (n - 1 - pos) % 255
        x_k = GF_EXP[power]
        x_k_inv = GF_EXP[(255 - power) % 255]

        # Wait: evaluate Omega(x_k_inv) and Lambda'(x_k_inv)
        # Standard Forney with S(x)=sum S_i x^i:
        # e_k = X_k * Omega(X_k^{-1}) / Lambda'(X_k^{-1})
        num = gf_mul(x_k, gf_poly_eval(omega_high, x_k_inv))
        den = gf_poly_eval(prime_high, x_k_inv)
        if den == 0:
            raise ValueError("Zero denominator in Forney algorithm")
        magnitude = gf_div(num, den)
        corrected[pos] ^= magnitude

    # Verify all syndromes are now zero
    if max(gf_poly_eval(corrected, GF_EXP[i]) for i in range(nsym)) != 0:
        raise ValueError("Reed-Solomon verification failed after correction")

    return corrected[:-nsym]
