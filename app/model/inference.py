import torch
import numpy as np
from PIL import Image
from typing import Dict, Optional
import os
import logging

from app.config import settings
from app.model.architecture import SkinConditionModel
from app.model.gradcam import GradCAM
from app.preprocessing.transforms import get_inference_transform
from app.preprocessing.face_detector import FaceDetector
from app.utils.helpers import numpy_to_base64

logger = logging.getLogger(__name__)


class ModelService:
    """
    Singleton-pattern model service. Loaded once at startup,
    shared across all requests via app.state.
    """

    def __init__(self):
        self.model: Optional[SkinConditionModel] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_inference_transform()
        self.face_detector = FaceDetector()
        self.labels = settings.CONDITION_LABELS
        self.threshold = settings.CONFIDENCE_THRESHOLD

    def load_model(self):
        """Load trained model weights. Falls back to pretrained backbone if no weights found."""
        self.model = SkinConditionModel(
            num_conditions=settings.NUM_CONDITIONS,
            pretrained=True,
        )

        model_path = settings.MODEL_PATH
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            logger.info(f"Loaded model weights from {model_path}")
        else:
            logger.warning(
                f"No model weights at {model_path}. Using pretrained EfficientNet backbone. "
                "Train the model first for accurate predictions."
            )

        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Model loaded on {self.device}")

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Dict:
        """
        Run inference on a PIL image.
        Returns scores and detected conditions.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Preprocess: face detection + crop
        face_image = self.face_detector.detect_and_crop(image)

        # Transform for model input
        tensor = self.transform(face_image).unsqueeze(0).to(self.device)

        # Forward pass
        logits = self.model(tensor)
        probabilities = torch.sigmoid(logits).squeeze(0).cpu().numpy()

        # Build response
        scores = {
            label: round(float(prob), 4)
            for label, prob in zip(self.labels, probabilities)
        }
        detected = {
            label: bool(prob >= self.threshold)
            for label, prob in zip(self.labels, probabilities)
        }

        return {"scores": scores, "detected": detected}

    def predict_with_heatmap(self, image: Image.Image) -> Dict:
        """
        Run inference + Grad-CAM heatmap generation.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        face_image = self.face_detector.detect_and_crop(image)
        tensor = self.transform(face_image).unsqueeze(0).to(self.device)

        # Inference with gradients for Grad-CAM
        self.model.eval()
        tensor.requires_grad_(False)

        logits = self.model(tensor)
        probabilities = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy()

        scores = {
            label: round(float(prob), 4)
            for label, prob in zip(self.labels, probabilities)
        }
        detected = {
            label: bool(prob >= self.threshold)
            for label, prob in zip(self.labels, probabilities)
        }

        # Generate Grad-CAM for the highest-confidence detected condition
        heatmap_b64 = None
        detected_indices = [
            i for i, prob in enumerate(probabilities) if prob >= self.threshold
        ]

        if detected_indices:
            # Use the condition with highest probability
            target_idx = max(detected_indices, key=lambda i: probabilities[i])
            grad_cam = GradCAM(self.model, self.model.get_features_layer())
            heatmap = grad_cam.generate(tensor, target_class=target_idx)
            overlay = grad_cam.overlay_on_image(face_image, heatmap)
            heatmap_b64 = numpy_to_base64(overlay)
            grad_cam.remove_hooks()

        return {
            "scores": scores,
            "detected": detected,
            "heatmap": heatmap_b64,
        }
