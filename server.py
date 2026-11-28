"""FastAPI backend serving the QR decoder web UI and /api/decode endpoint."""

import os
from pathlib import Path
import time
import cv2
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import uvicorn

from qr_decoder import decode_array

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="QR Code Decoder")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.post("/api/decode")
async def api_decode(file: UploadFile = File(...)) -> JSONResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        return JSONResponse({"ok": False, "error": "Empty file uploaded."}, status_code=400)

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if image is None:
        return JSONResponse({"ok": False, "error": "Invalid or unsupported image format."}, status_code=400)

    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        image = np.clip(bgr * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)

    t0 = time.perf_counter()
    try:
        res = decode_array(image)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return JSONResponse(
            {"ok": False, "error": str(exc), "decode_ms": round(elapsed_ms, 2)},
            status_code=200,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return JSONResponse(
        {
            "ok": True,
            "text": res.text,
            "version": res.version,
            "ec_level": res.ec_level,
            "mask_id": res.mask_id,
            "modes": res.modes,
            "decode_ms": round(elapsed_ms, 2),
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
