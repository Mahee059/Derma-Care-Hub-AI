import torch
import torch.nn as nn
from torchvision import models

from app.config import settings


class SkinConditionModel(nn.Module):
    """
    Multi-label skin condition classifier using EfficientNet-B0.
    Outputs raw logits for BCEWithLogitsLoss during training
    and sigmoid probabilities during inference.
    """

    def __init__(self, num_conditions: int = settings.NUM_CONDITIONS, pretrained: bool = True):
        super().__init__()
        # Load EfficientNet-B0 backbone
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)

        # Replace classifier head for multi-label output
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_conditions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits (num_conditions,)."""
        return self.backbone(x)

    def get_features_layer(self):
        """Returns the last convolutional layer for Grad-CAM."""
        return self.backbone.features[-1]
