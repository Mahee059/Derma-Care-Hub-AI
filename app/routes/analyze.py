from fastapi import APIRouter, UploadFile, File, Request, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from io import BytesIO
from pydantic import BaseModel
from typing import Optional
import logging

from app.utils.helpers import base64_to_pil

router = APIRouter()
logger = logging.getLogger(__name__)

# Max file size: 10MB
MAX_FILE_SIZE = 10 * 1024 * 1024


class Base64Request(BaseModel):
    image: str
    include_heatmap: bool = False


@router.post("")
async def analyze_image(
    request: Request,
    file: Optional[UploadFile] = File(None),
):
    """
    Analyze a skin image for conditions.
    Accepts multipart file upload.
    Query param: ?heatmap=true to include Grad-CAM overlay.
    """
    model_service = request.app.state.model_service
    include_heatmap = request.query_params.get("heatmap", "false").lower() == "true"

    if file is None:
        raise HTTPException(status_code=400, detail="No image provided. Send a file upload.")

    # Validate content type
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large. Max 10MB.")

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    try:
        if include_heatmap:
            result = model_service.predict_with_heatmap(image)
        else:
            result = model_service.predict(image)
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Analysis failed")


@router.post("/base64")
async def analyze_base64(request: Request, body: Base64Request):
    """
    Analyze a skin image from base64 string (for webcam frames).
    """
    model_service = request.app.state.model_service

    try:
        image = base64_to_pil(body.image)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image")

    try:
        if body.include_heatmap:
            result = model_service.predict_with_heatmap(image)
        else:
            result = model_service.predict(image)
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Analysis failed")
