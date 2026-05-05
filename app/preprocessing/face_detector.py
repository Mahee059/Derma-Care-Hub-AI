import cv2
import numpy as np
from PIL import Image
import logging

from app.config import settings

logger = logging.getLogger(__name__)


class FaceDetector:
    """Detect and crop face from image using OpenCV Haar Cascade."""

    def __init__(self):
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect_and_crop(self, image: Image.Image) -> Image.Image:
        """
        Detect face in image, crop and resize.
        Falls back to center crop if no face detected.
        """
        img_array = np.array(image.convert("RGB"))
        h, w = img_array.shape[:2]

        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        if len(faces) > 0:
            # Pick the largest face
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])

            # Add 20% padding
            padding = 0.2
            x_min = max(0, int(x - fw * padding))
            y_min = max(0, int(y - fh * padding))
            x_max = min(w, int(x + fw + fw * padding))
            y_max = min(h, int(y + fh + fh * padding))

            cropped = img_array[y_min:y_max, x_min:x_max]
            if cropped.size > 0:
                face_img = Image.fromarray(cropped)
                return face_img.resize(
                    (settings.IMAGE_SIZE, settings.IMAGE_SIZE),
                    Image.LANCZOS,
                )

        # Fallback: center crop
        logger.info("No face detected, using center crop")
        short_side = min(h, w)
        top = (h - short_side) // 2
        left = (w - short_side) // 2
        cropped = img_array[top : top + short_side, left : left + short_side]
        return Image.fromarray(cropped).resize(
            (settings.IMAGE_SIZE, settings.IMAGE_SIZE),
            Image.LANCZOS,
        )
