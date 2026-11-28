"""Benchmark our QR decoder against the HuggingFace dataset `devmandan/boofcv-qr-images-v2`."""

import argparse
from collections import defaultdict
import time
import cv2
from datasets import Image, load_dataset
import numpy as np

from qr_decoder import decode_array


def _hf_image_to_cv_array(img_obj) -> np.ndarray:
    """Decode raw HuggingFace Image(decode=False) bytes/path using OpenCV (no Pillow needed)."""
    raw_bytes = img_obj.get("bytes")
    if raw_bytes:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    else:
        image = cv2.imread(img_obj["path"], cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Failed to decode image from dataset entry")
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        image = np.clip(bgr * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    return image


def run_boofcv_benchmark(subset_filter: str = "all", limit: int | None = None) -> int:
    print("Loading dataset 'devmandan/boofcv-qr-images-v2' (split='test') ...")
    ds = load_dataset("devmandan/boofcv-qr-images-v2", split="test")
    ds = ds.cast_column("image", Image(decode=False))

    # 1. Exact-message evaluation on the 'decoding' subset (expected_message != None)
    dec_rows = [r for r in ds if r["subset"] == "decoding" and r["expected_message"] is not None]
    if limit is not None:
        dec_rows = dec_rows[:limit]

    dec_exact = 0
    dec_valid = 0
    dec_times: list[float] = []
    dec_failures: list[str] = []

    if subset_filter in ("all", "decoding"):
        for idx, row in enumerate(dec_rows):
            img = _hf_image_to_cv_array(row["image"])
            t0 = time.perf_counter()
            try:
                res = decode_array(img)
                dec_valid += 1
                got_norm = res.text.replace("\r\n", "\n").rstrip("\n")
                exp_norm = row["expected_message"].replace("\r\n", "\n").rstrip("\n")
                if got_norm == exp_norm:
                    dec_exact += 1
                else:
                    dec_failures.append(
                        f"  - [{idx}] {row['source_path']}: text mismatch "
                        f"(got {res.text[:40]!r}, expected {row['expected_message'][:40]!r})"
                    )
            except Exception as exc:
                dec_failures.append(f"  - [{idx}] {row['source_path']}: {exc}")
            dec_times.append((time.perf_counter() - t0) * 1000.0)

        n_dec = len(dec_rows)
        acc = (dec_exact / n_dec * 100.0) if n_dec else 0.0
        avg_ms = sum(dec_times) / len(dec_times) if dec_times else 0.0
        print("\n=== BoofCV 'decoding' Subset (Exact Text Match) ===")
        print(f"Total Samples     : {n_dec}")
        print(f"Exact Matches     : {dec_exact} / {n_dec}")
        print(f"Valid Decodes     : {dec_valid} / {n_dec}")
        print(f"Accuracy Score    : {acc:.2f}%")
        if dec_times:
            print(
                f"Decode Time (ms)  : avg={avg_ms:.2f} | min={min(dec_times):.2f} | max={max(dec_times):.2f}"
            )
        if dec_failures:
            print(f"\nDecoding Subset Failures ({len(dec_failures)}):")
            for msg in dec_failures[:15]:
                print(msg)
            if len(dec_failures) > 15:
                print(f"  ... and {len(dec_failures) - 15} more")

    # 2. Single-QR real-world decode rate on the 'detection' subset (n_qr_codes == 1)
    if subset_filter in ("all", "detection"):
        det_rows = [
            r for r in ds if r["subset"] == "detection" and r["n_qr_codes"] == 1
        ]
        if limit is not None:
            det_rows = det_rows[:limit]

        by_cat: dict[str, list[bool]] = defaultdict(list)
        det_times: list[float] = []
        det_passed = 0

        for row in det_rows:
            img = _hf_image_to_cv_array(row["image"])
            t0 = time.perf_counter()
            ok = False
            try:
                _ = decode_array(img)
                ok = True
                det_passed += 1
            except Exception:
                ok = False
            det_times.append((time.perf_counter() - t0) * 1000.0)
            by_cat[row["category"]].append(ok)

        n_det = len(det_rows)
        det_rate = (det_passed / n_det * 100.0) if n_det else 0.0
        avg_det_ms = sum(det_times) / len(det_times) if det_times else 0.0
        print("\n=== BoofCV Single-QR 'detection' Subset (Valid RS+BCH Decode Rate) ===")
        print(f"Total Single-QR   : {n_det}")
        print(f"Decoded Validly   : {det_passed} / {n_det} ({det_rate:.2f}%)")
        if det_times:
            print(
                f"Decode Time (ms)  : avg={avg_det_ms:.2f} | min={min(det_times):.2f} | max={max(det_times):.2f}"
            )
        print("\nBy Category:")
        for cat, results in sorted(by_cat.items()):
            ok_cnt = sum(results)
            print(
                f"  {cat:<18}: {ok_cnt:3d}/{len(results):3d} ({ok_cnt / len(results) * 100.0:5.1f}%)"
            )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark QR decoder on HuggingFace devmandan/boofcv-qr-images-v2."
    )
    parser.add_argument(
        "--subset",
        choices=["all", "decoding", "detection"],
        default="all",
        help="Which subset to evaluate (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of samples per subset.",
    )
    args = parser.parse_args()
    return run_boofcv_benchmark(subset_filter=args.subset, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
