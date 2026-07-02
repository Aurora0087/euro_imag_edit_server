import asyncio
import io
import logging
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image

from app.pipeline.background import remove_background, remove_hands
from app.pipeline.crop_composite import crop_to_product, place_on_white
from app.pipeline.lighting import fix_lighting, is_low_light
from app.storage.s3 import storage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/tiff"}
_MAX_BYTES = 20 * 1024 * 1024   # 20 MB
_AUTO_DELETE_AFTER = 30 * 60    # 30 minutes


async def _schedule_delete(image_id: str) -> None:
    await asyncio.sleep(_AUTO_DELETE_AFTER)
    storage.delete(f"original/{image_id}.jpg", f"processed/{image_id}.jpg")
    logger.info("Auto-deleted images for job %s after 30 min", image_id)


@router.post("/process")
async def process_image(file: UploadFile = File(...)) -> JSONResponse:
    if file.content_type not in _ALLOWED_TYPES:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")

    raw = await file.read()
    if len(raw) > _MAX_BYTES:
        raise HTTPException(413, "File too large — max 20 MB")

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not decode image")

    logger.info("Processing %s (%dx%d)", file.filename, *image.size)

    if is_low_light(image):
        logger.info("Low-light detected — applying CLAHE")
        image = fix_lighting(image)

    logger.info("Removing background")
    no_bg = remove_background(image)

    logger.info("Removing hands")
    clean = remove_hands(no_bg)

    cropped = crop_to_product(clean)
    final = place_on_white(cropped)

    image_id = str(uuid.uuid4())

    storage.upload(f"original/{image_id}.jpg", io.BytesIO(raw), "image/jpeg")

    proc_buf = io.BytesIO()
    final.save(proc_buf, format="JPEG", quality=95)
    proc_buf.seek(0)
    storage.upload(f"processed/{image_id}.jpg", proc_buf, "image/jpeg")

    asyncio.create_task(_schedule_delete(image_id))

    return JSONResponse({
        "id": image_id,
        "original_url": f"/api/images/{image_id}/original",
        "processed_url": f"/api/images/{image_id}/processed",
    })


@router.get("/images/{image_id}/{kind}")
async def get_image(image_id: str, kind: str) -> StreamingResponse:
    if kind not in ("original", "processed"):
        raise HTTPException(404)

    body, content_type = storage.stream(f"{kind}/{image_id}.jpg")
    if body is None:
        raise HTTPException(404, "Image not found or already deleted")

    return StreamingResponse(body, media_type=content_type)
