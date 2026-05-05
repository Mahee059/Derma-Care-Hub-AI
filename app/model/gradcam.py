import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from typing import Optional

from app.config import settings


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for model explainability.
    Highlights which regions of the image contributed to each prediction.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._forward_handle = self.target_layer.register_forward_hook(forward_hook)
        self._backward_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def remove_hooks(self):
        """Clean up hooks to prevent memory leaks."""
        self._forward_handle.remove()
        self._backward_handle.remove()

    def generate(self, input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
        """
        Generate the Grad-CAM heatmap for the given target class.
        Returns a normalized heatmap as numpy array (H, W) in [0, 1].
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        # Forward
        output = self.model(input_tensor)

        # Zero existing grads and backward for target class
        self.model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward(retain_graph=True)

        # Pool gradients across spatial dimensions
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)

        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        cam = F.relu(cam)  # Only positive contributions

        # Upsample to input size
        cam = F.interpolate(
            cam,
            size=(settings.IMAGE_SIZE, settings.IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    @staticmethod
    def overlay_on_image(
        image: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Overlay heatmap on the original image.
        Returns BGR numpy array suitable for encoding.
        """
        img = image.resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE))
        img_array = np.array(img)

        # Convert heatmap to color map
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # Convert image to BGR if needed
        if len(img_array.shape) == 2:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
        elif img_array.shape[2] == 4:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        else:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        overlay = cv2.addWeighted(img_bgr, 1 - alpha, colored_heatmap, alpha, 0)
        return overlay
