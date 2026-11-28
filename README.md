# Pure-Math ISO/IEC 18004 QR Code Decoder

A mathematically exact **ISO/IEC 18004** QR Code decoder built from first principles in Python, paired with a FastAPI backend, a browser-based upload & live camera scanner frontend, a CLI tool, and a 100-sample automated benchmark suite.

`opencv-python` and `numpy` are used **strictly** for image I/O, grayscale conversion, thresholding, and matrix linear algebra — **no** QR-scanning libraries (`cv2.QRCodeDetector`, `pyzbar`, `zxing`, `jsQR`, etc.) are used anywhere in the backend or frontend.

---

## Quantitative Performance Benchmarks

Evaluated across `100` randomly generated QR PNGs spanning Versions `1–7`, Error Correction Levels `L/M/Q/H`, Masks `0–7`, and 6 payload types (URLs, Wi-Fi configs, numeric IDs, alphanumeric codes, emails, and UTF-8 JSON):

| Category / Metric | Result | Notes |
| :--- | :--- | :--- |
| **Overall Decode Accuracy** | **98 / 100 (98.00%)** | Measured via `benchmark_100.py` |
| **Average Decode Latency** | **13.37 ms** | `min = 3.15 ms`, `max = 35.54 ms` |
| **Clean Scans (`4–14 px/module`)** | **17 / 17 (100.0%)** | Exact recovery across sizes |
| **Cardinal Rotations (`90°`, `180°`, `270°`)** | **17 / 17 (100.0%)** | Cross-product corner orientation |
| **Arbitrary Rotations (`±12°` to `210°`, `45°`)** | **17 / 17 (100.0%)** | Rotation-adjusted module sizing |
| **Uneven Lighting / Shading** | **16 / 16 (100.0%)** | Otsu + Gaussian adaptive thresholding |
| **Partial Occlusion (Data Patch Missing)** | **16 / 16 (100.0%)** | `GF(2^8)` Reed-Solomon recovery |
| **Perspective Warps** | **15 / 17 (88.2%)** | `100%` on V2+; 2 V1 cases lack alignment pattern |

### HuggingFace BoofCV Real-World Benchmark (`devmandan/boofcv-qr-images-v2`)

| Subset / Category | Decoded / Total | Accuracy / Rate |
| :--- | :---: | :---: |
| **`decoding` Subset (Exact Text Match)** | **26 / 26** | **100.00%** (`avg = 26.95 ms`) |
| **Single-QR `detection` Subset (All Categories)** | **192 / 295** | **65.08%** (`avg = 352.23 ms`) |
| — `shadows` | `10 / 10` | `100.0%` |
| — `blurred` | `26 / 30` | `86.7%` |
| — `nominal` | `44 / 52` | `84.6%` |
| — `pathological` | `19 / 23` | `82.6%` |
| — `curved` | `27 / 39` | `69.2%` |
| — `monitor` | `11 / 17` | `64.7%` |
| — `glare` | `28 / 47` | `59.6%` |
| — `close` | `19 / 40` | `47.5%` |
| — `damaged` | `8 / 31` | `25.8%` |
| — `noncompliant` | `0 / 6` | `0.0%` |

---

## Core Architecture and Data Flow

```text
                      +-----------------------------------+
                      |   Web UI / CLI / Python Frame     |
                      | (Upload Image or Live Camera Feed)|
                      +-----------------------------------+
                                        |
                                        v
                      +-----------------------------------+
                      |  OpenCV Preprocessing             |
                      |  (Grayscale + Otsu / Adaptive)    |
                      +-----------------------------------+
                                        |
                                        v
                      +-----------------------------------+
                      |  Pattern Detection & Geometry     |
                      |  - Finders (1:1:3:1:1) -> TL,TR,BL|
                      |  - Alignment (1:1:1:1:1) for V>=2 |
                      |  - 8-DOF Homography (np.linalg)   |
                      +-----------------------------------+
                                        |
                                        v
                      +-----------------------------------+
                      |  Metadata Extraction (BCH Codes)  |
                      |  - Format Info: BCH(15,5) ^ 0x5412|
                      |  - Version Info (V>=7): BCH(18,6) |
                      +-----------------------------------+
                                        |
                                        v
                      +-----------------------------------+
                      |  Matrix Unmask & De-interleave    |
                      |  - Mask 0..7 removal              |
                      |  - 2-col zig-zag (skip col 6)     |
                      |  - Group 1 / Group 2 block split  |
                      +-----------------------------------+
                                        |
                                        v
                      +-----------------------------------+
                      |  GF(2^8) Reed-Solomon (0x11D)     |
                      |  Syndromes -> Berlekamp-Massey -> |
                      |  Chien Search -> Forney Correction|
                      +-----------------------------------+
                                        |
                                        v
                      +-----------------------------------+
                      |  Bitstream Payload Decoder        |
                      |  (Numeric, Alnum, Byte, Kanji, ECI|
                      +-----------------------------------+
```

### Core Mathematical & Algorithmic Working

1. **Image Preprocessing (`qr_decoder/preprocess.py`)**:
   - Alpha-composites transparent PNGs onto white, converts to 8-bit grayscale, and binarizes into `0/1` modules using **Otsu's global threshold** with automatic fallback to **Gaussian adaptive thresholding** (`adaptive`) and **fine-scale blurred adaptive thresholding** (`adaptive_fine`, `3×3` Gaussian blur + `min_dim // 10` window) for glare, shadows, and monitor moiré.
2. **Finder & Alignment Detection (`qr_decoder/geometry.py`)**:
   - Scans horizontal run-lengths (`np.flatnonzero`) for the `1:1:3:1:1` finder ratio, cross-checks vertically, clusters hits within `1.5 × module_size`, and scores candidate triples by hit count, scale consistency, and right-angle geometry.
   - Identifies **Top-Left (TL)** as the vertex opposite the longest triangle edge, then assigns **Top-Right (TR)** and **Bottom-Left (BL)** via the 2D cross product `(TR - TL) × (BL - TL)`.
   - Recovers rotation-invariant module size via $m_{\text{true}} = m_{\text{axis}} \cdot \max(|\cos\theta|, |\sin\theta|)$ to prevent $\sqrt{2}$ overestimation at `45°` rotations, with `est_version ± 1` fallback for Versions `1–6`.
   - For $V \ge 2$, searches a `10 × avg_mod` window around the extrapolated bottom-right `1:1:1:1:1` alignment pattern (allowing outer dark rings to touch adjacent data modules).
3. **8-DOF Perspective Homography & 5-Point Sampling (`qr_decoder/geometry.py`)**:
   - Solves the $8 \times 8$ linear system for the $3 \times 3$ projective matrix $H$ ($h_{22} = 1$) using 4 point pairs (`TL`, `TR`, `BL`, and alignment pattern for $V \ge 2$, or affine 4th corner for $V = 1$), then samples each module using a **5-point sub-module majority vote** (`±0.18` modules around `(c + 0.5, r + 0.5)`).
4. **BCH Metadata Decoding (`qr_decoder/ecc.py`, `qr_decoder/matrix.py`)**:
   - Decodes both primary and backup 15-bit format strips using **BCH(15, 5)** (unmasked with `0x5412`, generator $x^{10} + x^8 + x^5 + x^4 + x^2 + x + 1$), picking the strip with the smallest Hamming distance ($\le 3$ bit errors).
   - For $V \ge 7$, decodes the 18-bit version blocks using **BCH(18, 6)** (generator $x^{12} + x^{11} + x^{10} + x^9 + x^8 + x^5 + x^2 + 1$).
5. **Unmasking & Zig-Zag De-interleaving (`qr_decoder/matrix.py`)**:
   - Reserves all function modules, applies the inverse of Mask `0–7`, reads 8-bit codewords in the standard 2-column upward/downward zig-zag (skipping timing column `6`), and de-interleaves Group 1 / Group 2 blocks per ISO/IEC 18004 Table 9 (`qr_decoder/tables.py`).
6. **Reed-Solomon Error Correction over $\text{GF}(2^8)$ (`qr_decoder/ecc.py`)**:
   - Uses primitive polynomial $x^8 + x^4 + x^3 + x^2 + 1$ (`0x11D`) with `exp`/`log` tables: computes **Syndromes**, solves the error locator polynomial $\Lambda(x)$ via **Berlekamp-Massey**, locates error positions via **Chien search**, and computes error magnitudes via **Forney's algorithm**.
7. **Bitstream Decoding (`qr_decoder/bitstream.py`)**:
   - Parses 4-bit mode indicators and version-tiered character counts for **Numeric**, **Alphanumeric**, **Byte (UTF-8 / Latin-1)**, **Kanji (Shift-JIS)**, and **ECI** segments.

---

## Technology Stack

### Core Decoder & Backend
- **Language**: Python 3.10+
- **Image I/O & Array Math**: `opencv-python` (`cv2`), `numpy`
- **Web Framework**: FastAPI, Uvicorn, `python-multipart`

### Web Frontend
- **Markup & Styling**: HTML5, CSS3 (clean dark-mode UI)
- **Logic & Camera**: Vanilla JavaScript (`Fetch API`, `navigator.mediaDevices.getUserMedia`, HTML5 `<canvas>`)

---

## Repository Structure

```text
QR Decoder Scratch/
|-- qr_decoder/
|   |-- __init__.py           # Public API exports: decode_image(), decode_array()
|   |-- bitstream.py          # BitReader & Numeric/Alnum/Byte/Kanji/ECI decoders
|   |-- decoder.py            # End-to-end decoding pipeline & QRDecodeResult
|   |-- ecc.py                # BCH(15,5), BCH(18,6) & GF(2^8) Reed-Solomon ECC
|   |-- geometry.py           # Finder/alignment detection & 8-DOF homography
|   |-- matrix.py             # Format/version read, unmasking & de-interleaving
|   |-- preprocess.py         # OpenCV image loading, grayscale & Otsu/adaptive binarize
|   `-- tables.py             # ISO/IEC 18004 EC blocks (V1-40), alignment & alpha maps
|-- web/
|   |-- app.js                # Drag-and-drop upload, live camera scan & result card
|   |-- index.html            # Single-page UI (Upload Mode, Live Scanner, Result Card)
|   `-- styles.css            # Responsive dark-mode styling
|-- samples/
|   `-- hello_world.png       # Sample QR PNG for quick CLI/API verification
|-- tests/
|   |-- test_decoder.py       # End-to-end PNG decoding tests (V1, V2, V7)
|   |-- test_ecc.py           # EC table invariants, BCH & Reed-Solomon unit tests
|   |-- test_geometry.py      # Homography & finder/alignment detection tests
|   `-- test_robustness.py    # Size, 90/180/270/45 deg rotation & occlusion tests
|-- benchmark_100.py          # 100-QR generator & accuracy/latency benchmark runner
|-- benchmark_boofcv.py       # HuggingFace devmandan/boofcv-qr-images-v2 benchmark
|-- cli.py                    # Terminal CLI decoder
|-- Dockerfile                # Container image for cloud deployment
|-- render.yaml               # Render Web Service deployment config
|-- requirements.txt          # Production Python dependencies
|-- requirements-dev.txt      # Dev/benchmark dependencies (includes HuggingFace datasets)
|-- server.py                 # FastAPI web server & /api/decode endpoint
|-- .gitignore                # Git exclusions
`-- README.md
```

---

## Installation and Setup

### Prerequisites
- Python 3.10 or higher
- `pip`

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd "QR Decoder Scratch"
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage Instructions

### Option 1: Web Frontend (Upload & Live Camera Scanner)
Start the FastAPI server:
```bash
python server.py
```
Open **`http://127.0.0.1:8000`** in your browser:
- **Upload Image Tab**: Drag and drop a QR image (`PNG`, `JPG`, `BMP`, `WEBP`) or click to browse. The decoded text, clickable URL (if applicable), copy button, and QR metadata appear immediately.
- **Live Scanner Tab**: Click **Start Camera**, allow webcam access, and hold a QR code in front of the camera. Frames are captured every `300 ms` and decoded automatically on the backend.

### Option 2: Command-Line Interface (CLI)
Decode any QR image directly from the terminal:
```bash
# Print only the decoded text
python cli.py samples/hello_world.png

# Print full metadata (Version, EC Level, Mask ID, Modes, Text)
python cli.py samples/hello_world.png -v
```

### Option 3: Python API
Integrate the decoder directly into your own Python scripts:
```python
from qr_decoder import decode_image, decode_array

# 1. Decode from an image file path
result = decode_image("samples/hello_world.png")
print(result.text)       # "Hello, QR World!"
print(result.version)    # 1
print(result.ec_level)   # "L"
print(result.mask_id)    # 2
print(result.modes)      # ["BYTE"]

# 2. Decode directly from an OpenCV BGR or grayscale NumPy array
# result = decode_array(frame)
```

---

## Evaluation Benchmark & Unit Tests

### Run the Unit & Robustness Test Suite
```bash
python -m unittest discover -s tests -v
```

### Run the 100-QR Benchmark
Generates (if missing) 100 diverse QR PNGs in `samples/benchmark_100/` and prints accuracy, latency, and per-category breakdowns:
```bash
python benchmark_100.py

# Force-regenerate all 100 sample PNGs before benchmarking:
python benchmark_100.py --regenerate
```

### Run the HuggingFace BoofCV Benchmark (`devmandan/boofcv-qr-images-v2`)
Evaluates exact-text accuracy on the `decoding` subset and real-world decode rate across all single-QR `detection` categories (requires `pip install -r requirements-dev.txt`):
```bash
python benchmark_boofcv.py
# Or evaluate only the 'decoding' subset:
python benchmark_boofcv.py --subset decoding
```

---

## REST API Specification

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the web frontend (`web/index.html`). |
| `/health` | `GET` | Health-check endpoint returning `{"status": "ok"}`. |
| `/static/*` | `GET` | Serves frontend CSS and JavaScript assets. |
| `/api/decode` | `POST` | Accepts `multipart/form-data` (`file`) and returns decoded QR text & metadata. |

### Sample Response (`POST /api/decode`)
```json
{
  "ok": true,
  "text": "Hello, QR World!",
  "version": 1,
  "ec_level": "L",
  "mask_id": 2,
  "modes": ["BYTE"],
  "decode_ms": 7.59
}
```

---

## Cloud Deployment (Live HTTPS Link)

Because the repository includes [render.yaml](render.yaml) and [Dockerfile](Dockerfile), you can deploy it directly to get a live HTTPS URL (required by browsers for live camera scanning):

### Option A: Render (1-Click Blueprint / Web Service)
1. Push this repository to GitHub.
2. In Render, select **New + → Blueprint** (or **Web Service**) and connect the repo.
3. Render automatically reads `render.yaml` (`pip install -r requirements.txt` and `uvicorn server:app --host 0.0.0.0 --port $PORT`).

### Option B: Docker
```bash
docker build -t qr-decoder .
docker run -p 8000:8000 qr-decoder
```

---

# 📄 License

This project is licensed under the [MIT License](LICENSE).

---

# Author

## Shivam Singh

### Connect with Me

- [GitHub](https://github.com/shivam183-star)
- [LinkedIn](https://www.linkedin.com/in/shivam-singh-15b79a31a/)

---

# Support

If you found this project useful:

- Give it a ⭐ on GitHub
- Share it with others
- Fork the repository

---

# Note

This project is intended for educational and portfolio purposes.
