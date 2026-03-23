import io
import os
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Camera Upload API",
    description="FastAPI backend for receiving camera uploads and returning image dimensions.",
    version="1.0.0",
)

# Allow CORS for typical local development / LAN usage
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def health_check() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image_stream = io.BytesIO(contents)
        image = Image.open(image_stream)
        width, height = image.size

        # Persist the image to disk
        safe_filename = os.path.basename(file.filename or "upload.jpg")
        target_path = UPLOAD_DIR / safe_filename

        with open(target_path, "wb") as out_file:
            out_file.write(contents)

        return JSONResponse(
            {
                "filename": safe_filename,
                "width": width,
                "height": height,
                "detail": "Image uploaded successfully.",
            }
        )
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - generic safety net
        raise HTTPException(status_code=500, detail=f"Error processing image: {exc}") from exc
