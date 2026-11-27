"""Command-line interface for the QR Code decoder."""

import argparse
import sys

from qr_decoder import decode_image


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Decode a QR code image using pure-math ISO/IEC 18004 algorithms."
    )
    parser.add_argument("image", help="Path to QR code image (PNG, JPG, BMP)")
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Print QR metadata (version, EC, mask, modes)"
    )
    args = parser.parse_args()

    try:
        result = decode_image(args.image)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.verbose:
        print(f"Version : {result.version}")
        print(f"EC Level: {result.ec_level}")
        print(f"Mask ID : {result.mask_id}")
        print(f"Modes   : {', '.join(result.modes)}")
        print(f"Text    : {result.text}")
    else:
        print(result.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
