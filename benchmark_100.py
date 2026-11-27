"""Generate and benchmark 100 diverse QR PNGs (sizes, rotations, warps, shading, occlusions)."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
import cv2
import numpy as np

from qr_decoder import decode_image
from qr_decoder.tables import ALPHANUMERIC_CHARS, EC_TABLE
from tests.test_decoder import _encode_qr_matrix

BENCHMARK_DIR = Path(__file__).resolve().parent / "samples" / "benchmark_100"


def _pick_version(text: str, mode: str, ec_level: str) -> int:
    """Select the smallest QR version (1-15) that fits the encoded payload."""
    if mode == "NUMERIC":
        data_bits = (len(text) // 3) * 10 + (7 if len(text) % 3 == 2 else (4 if len(text) % 3 == 1 else 0))
    elif mode == "ALPHANUMERIC":
        data_bits = (len(text) // 2) * 11 + (6 if len(text) % 2 == 1 else 0)
    else:
        data_bits = len(text.encode("utf-8")) * 8

    for version in range(1, 16):
        tier = 0 if version <= 9 else 1
        if mode == "NUMERIC":
            hdr = 4 + (10, 12)[tier]
        elif mode == "ALPHANUMERIC":
            hdr = 4 + (9, 11)[tier]
        else:
            hdr = 4 + (8, 16)[tier]
        _, g1_b, g1_d, g2_b, g2_d = EC_TABLE[(version, ec_level)]
        cap_bits = (g1_b * g1_d + g2_b * g2_d) * 8
        if hdr + data_bits + 4 <= cap_bits:
            return version
    raise ValueError("Payload too long for benchmark version range")


def _random_payload(rng: random.Random, idx: int) -> tuple[str, str, str]:
    """Return (text, mode, payload_type)."""
    kind = idx % 6
    if kind == 0:
        slug = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=rng.randint(6, 14)))
        return f"https://example.com/q/{slug}?v={rng.randint(1, 99)}", "BYTE", "url"
    if kind == 1:
        ssid = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=6))
        pw = "".join(rng.choices("abcdefghijkmnpqrstuvwxyz23456789", k=8))
        return f"WIFI:T:WPA;S:NET-{ssid};P:{pw};;", "BYTE", "wifi"
    if kind == 2:
        digits = "".join(rng.choices("0123456789", k=rng.randint(8, 24)))
        return digits, "NUMERIC", "numeric_id"
    if kind == 3:
        chars = "".join(rng.choices(ALPHANUMERIC_CHARS[:-1], k=rng.randint(8, 20)))
        return chars, "ALPHANUMERIC", "alphanumeric"
    if kind == 4:
        user = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(5, 10)))
        return f"mailto:{user}@example.org", "BYTE", "email"
    note = rng.choice(["café", "naïve", "✓ ok", "QR#2026", "hello"])
    return f'{{"id":{idx},"status":"{note}"}}', "BYTE", "json_utf8"


def _apply_variation(
    gray: np.ndarray, rng: random.Random, category: str
) -> np.ndarray:
    """Apply size/rotation/perspective/shading/occlusion variation to a rendered QR."""
    h, w = gray.shape
    if category == "clean":
        return gray
    if category == "rotated_cardinal":
        return np.rot90(gray, k=rng.choice([1, 2, 3])).copy()
    if category == "rotated_arbitrary":
        angle = rng.choice([-35, -20, -12, 12, 22, 35, 45, 135, 210])
        diag = int(np.ceil(np.hypot(w, h))) + 40
        canvas = np.full((diag, diag), 255, dtype=np.uint8)
        y0, x0 = (diag - h) // 2, (diag - w) // 2
        canvas[y0 : y0 + h, x0 : x0 + w] = gray
        M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), float(angle), 1.0)
        return cv2.warpAffine(canvas, M, (diag, diag), borderValue=255)
    if category == "perspective":
        pad = 24
        canvas = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        ch, cw = canvas.shape
        dx = rng.randint(8, 18)
        dy = rng.randint(8, 18)
        src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
        dst = np.float32([[dx, dy], [cw - dx, dy + 6], [cw - 4, ch - dy], [dx + 4, ch - 4]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(canvas, M, (cw, ch), borderValue=255)
    if category == "shaded":
        grad = np.linspace(0.55, 1.0, w, dtype=np.float32)[None, :]
        return np.clip(gray.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    if category == "occluded":
        out = gray.copy()
        # Small white patch in the bottom-right data region
        cy, cx = int(h * 0.65), int(w * 0.65)
        patch = max(8, min(18, w // 18))
        out[cy : cy + patch, cx : cx + patch] = 255
        return out
    return gray


def generate_dataset(out_dir: Path, count: int = 100, seed: int = 20261127) -> list[dict]:
    """Generate `count` random QR PNGs and save manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    categories = [
        "clean",
        "rotated_cardinal",
        "rotated_arbitrary",
        "perspective",
        "shaded",
        "occluded",
    ]
    manifest: list[dict] = []

    for i in range(count):
        text, mode, payload_type = _random_payload(rng, i)
        category = categories[i % len(categories)]
        ec_level = "H" if category == "occluded" else rng.choice(["L", "M", "Q", "H"])
        mask_id = rng.randrange(8)
        version = _pick_version(text, mode, ec_level)
        scale = rng.choice([4, 6, 8, 10, 12, 14])

        mat = _encode_qr_matrix(text, mode, version, ec_level, mask_id)
        padded = np.pad(mat, 4, constant_values=0)
        img = np.kron(padded, np.ones((scale, scale), dtype=np.uint8))
        gray = ((1 - img) * 255).astype(np.uint8)
        varied = _apply_variation(gray, rng, category)

        fname = f"qr_{i:03d}_{category}_v{version}_{ec_level}.png"
        cv2.imwrite(str(out_dir / fname), varied)
        manifest.append(
            {
                "file": fname,
                "text": text,
                "mode": mode,
                "payload_type": payload_type,
                "category": category,
                "version": version,
                "ec_level": ec_level,
                "mask_id": mask_id,
                "scale": scale,
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_benchmark(out_dir: Path, regenerate: bool = False) -> int:
    manifest_path = out_dir / "manifest.json"
    if regenerate or not manifest_path.is_file():
        print(f"Generating 100 random QR PNGs in {out_dir} ...")
        manifest = generate_dataset(out_dir, count=100)
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    total = len(manifest)
    passed = 0
    times_ms: list[float] = []
    by_category: dict[str, list[bool]] = defaultdict(list)
    by_type: dict[str, list[bool]] = defaultdict(list)
    failures: list[str] = []

    for item in manifest:
        img_path = out_dir / item["file"]
        t0 = time.perf_counter()
        ok = False
        err_msg = ""
        try:
            res = decode_image(img_path)
            if res.text == item["text"]:
                ok = True
            else:
                err_msg = f"mismatch (got {res.text!r}, expected {item['text']!r})"
        except Exception as exc:
            err_msg = str(exc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)

        if ok:
            passed += 1
        else:
            failures.append(f"  - {item['file']}: {err_msg}")
        by_category[item["category"]].append(ok)
        by_type[item["payload_type"]].append(ok)

    accuracy = (passed / total) * 100.0 if total else 0.0
    avg_ms = sum(times_ms) / len(times_ms) if times_ms else 0.0
    min_ms = min(times_ms) if times_ms else 0.0
    max_ms = max(times_ms) if times_ms else 0.0

    print("\n=== QR Decoder 100-Sample Benchmark ===")
    print(f"Decoded Correctly : {passed} / {total}")
    print(f"Accuracy Score    : {accuracy:.2f}%")
    print(f"Decode Time (ms)  : avg={avg_ms:.2f} | min={min_ms:.2f} | max={max_ms:.2f}")

    print("\nBy Distortion Category:")
    for cat, results in sorted(by_category.items()):
        cat_ok = sum(results)
        print(f"  {cat:<20}: {cat_ok:2d}/{len(results):2d} ({cat_ok / len(results) * 100:.1f}%)")

    print("\nBy Payload Type:")
    for ptype, results in sorted(by_type.items()):
        pt_ok = sum(results)
        print(f"  {ptype:<20}: {pt_ok:2d}/{len(results):2d} ({pt_ok / len(results) * 100:.1f}%)")

    if failures:
        print(f"\nFailures ({len(failures)}):")
        for line in failures[:15]:
            print(line)
        if len(failures) > 15:
            print(f"  ... and {len(failures) - 15} more")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark QR decoder on 100 random QR PNGs.")
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate the 100 sample QR PNGs before running the benchmark.",
    )
    args = parser.parse_args()
    return run_benchmark(BENCHMARK_DIR, regenerate=args.regenerate)


if __name__ == "__main__":
    raise SystemExit(main())
